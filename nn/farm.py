"""Uses the machine it runs on: worker processes that fly the drones (training) or whole test flights, and the fastest
device for learning. PILOT_CORES=N limits the cores (shared machines), PILOT_DEVICE=cpu|cuda|mps skips the timing."""
import multiprocessing as mp
import os
import subprocess
import sys
import time

import numpy as np

SHARD = 128  # drones simulated together: 1024 cost only 3x as much as 64, the rest is numpy's overhead per call


def cores():
    """Cores worth using: physical ones, on a Mac only the fast ones."""
    if os.environ.get("PILOT_CORES"):
        return max(1, int(os.environ["PILOT_CORES"]))
    if sys.platform == "darwin":
        return int(subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True).stdout or 4)
    try:
        ids = {tuple(l.split(",")) for l in subprocess.run(["lscpu", "-p=Core,Socket"], capture_output=True, text=True).stdout.splitlines() if l[:1].isdigit()}
        return max(1, min(len(ids) or os.cpu_count(), len(os.sched_getaffinity(0))))
    except (OSError, AttributeError):
        return max(1, (os.cpu_count() or 2) // 2)


def _collect(env, w, std, T, rng):
    """T steps of one shard with the network's weights, and everything PPO needs but the critic's values."""
    from nn import rl_pilot as R
    n, full = env.num_envs, env.full
    O, A, L, W, D = (np.empty((T, n, *k), np.float32) for k in ((full.shape[1],), (R.N_ACT,), (), (), ()))
    cut, eps = [], []
    for t in range(T):
        mean = R.nn_forward(w, full[:, :R.N_OBS])
        z = rng.standard_normal(mean.shape, np.float32)
        a = mean + std * z
        O[t], A[t], L[t] = full, a, (-0.5 * z ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi)).sum(1)
        env.step_async(a)
        full, W[t], D[t], infos = env.step_wait()
        for i in np.flatnonzero(D[t]):
            eps.append(infos[i]["episode"])
            if infos[i]["TimeLimit.truncated"]:
                cut.append((t, i, infos[i]["terminal_observation"]))
    env.full = full
    return O, A, L, W, D, full, cut, eps


def _worker(pipe, seeds, seed=0):
    from nn import rl_pilot as R
    envs, rng = {}, np.random.default_rng([seeds[0], 99, seed]) if seeds else None
    while True:
        what, x = pipe.recv()
        if what == "stop":
            return
        try:
            if what == "run":
                pipe.send(R.run(**x))
            else:  # collect
                out = []
                for k in seeds:
                    e = envs.get(k) or R.PilotEnv(SHARD, k + 1000 * seed)
                    e.difficulty, e.anchor_w, e.anchor = x["difficulty"], x["anchor_w"], x["anchor"]
                    e.s.delay_range, e.s.lag_range, e.snap, e.easy = x["delay_range"], x["lag_range"], x["snap"], x["easy"]
                    if k not in envs:
                        e.full = e.reset()
                        envs[k] = e
                    out.append(_collect(e, x["w"], x["std"], x["T"], rng))
                pipe.send(out)
        except Exception as err:  # or the main process would wait forever
            import traceback
            pipe.send(RuntimeError(f"{err}\n{traceback.format_exc()}"))


class Farm:
    def __init__(self, drones=0, seed=0):
        shards = list(range(drones // SHARD))
        self.n = min(cores(), len(shards)) if shards else cores()
        one = {k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
        old = {k: os.environ.get(k) for k in one}
        os.environ.update(one)  # one thread each: the parallelism is the processes
        ctx, self.pipes, self.procs = mp.get_context("spawn"), [], []
        for k in range(self.n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, shards[k::self.n], seed), daemon=True)
            p.start()
            b.close()
            self.pipes.append(a)
            self.procs.append(p)
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
        self.order = [s for k in range(self.n) for s in shards[k::self.n]]

    @staticmethod
    def _get(pipe):
        r = pipe.recv()
        if isinstance(r, Exception):
            raise r
        return r

    def collect(self, **x):
        """One result per shard, in the order of the shards."""
        for p in self.pipes:
            p.send(("collect", x))
        out = [r for p in self.pipes for r in self._get(p)]
        return [r for _, r in sorted(zip(self.order, out), key=lambda q: q[0])]

    def runs(self, jobs):
        """rl_pilot.run(**job) for every job, spread over the workers; results in the same order."""
        out, todo, busy = [None] * len(jobs), list(range(len(jobs)))[::-1], {}
        while todo or busy:
            for p in self.pipes:
                if p not in busy and todo:
                    busy[p] = todo.pop()
                    p.send(("run", jobs[busy[p]]))
            for p in mp.connection.wait(list(busy)):
                out[busy.pop(p)] = self._get(p)
        return out

    def close(self):
        for p in self.pipes:
            try:
                p.send(("stop", None))
            except OSError:
                pass
        for p in self.procs:
            p.join(2)
            if p.is_alive():
                p.terminate()


def fastest_device(make_policy, dim, n_act, batch):
    """(device, threads) that learns fastest here, by timing a few real batches."""
    import torch
    tries = [("cpu", t) for t in sorted({1, max(1, cores() // 2), cores()})]
    tries += [("cuda", cores())] if torch.cuda.is_available() else []
    tries += [("mps", cores())] if torch.backends.mps.is_available() else []
    if os.environ.get("PILOT_DEVICE"):
        tries = [t for t in tries if t[0] == os.environ["PILOT_DEVICE"]][-1:]
    x, a = torch.randn(batch, dim), torch.randn(batch, n_act)
    best = None
    for dev, threads in tries:
        try:
            torch.set_num_threads(threads)
            p = make_policy().to(dev)
            opt = torch.optim.Adam(p.parameters())
            for k in range(14):
                if k == 4:
                    t = time.time()
                v, lp, _ = p.evaluate_actions(x.to(dev), a.to(dev))
                loss = (v ** 2).mean() - lp.mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                float(loss.detach())
            ms = 100 * (time.time() - t)
        except RuntimeError as err:  # out of memory, unsupported
            print(f"learning on {dev}: not possible ({str(err)[:80]})")
            continue
        print(f"learning on {dev}, {threads} threads: {ms:.1f} ms a batch", flush=True)
        if best is None or ms < best[0]:
            best = (ms, dev, threads)
    torch.set_num_threads(best[2])
    return best[1]
