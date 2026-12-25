#!/bin/bash
# Trains a network from zero exactly as Condor or Eagle was trained, then examines it (six exams, score, PASS / FAIL).
#
#     nn/train.sh condor 1     # recipe, seed -> nn/out/condor-1/: condor-1.zip, train.log, accept.txt (the exams), env.txt (packages)
#     nn/train.sh eagle 2
#
# Training runs on the commit the recipe was made with (unpacked into nn/out/code-COMMIT), whatever the repo looks like
# today; the exams run on today's code, so that all networks are compared by the same rule.
# Needs a git clone and .venv (nn/README.md). Never overwrites a network. OUT=DIR puts the results elsewhere.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT=$PWD; PY=${PY:-$ROOT/.venv/bin/python}
recipe=${1:-}; seed=${2:-}
[[ "$seed" =~ ^[0-9]+$ ]] || { echo "usage: nn/train.sh condor|eagle SEED" >&2; exit 2; }

mkdir -p "${OUT:-nn/out}"; OUT=$(cd "${OUT:-nn/out}" && pwd)
N=$recipe-$seed; DIR=$OUT/$N; NET=$DIR/$N.zip; LOG=$DIR/train.log
case "$recipe" in
  condor) COMMIT=e8b4aca;;  # 50M steps: whole flights, from 25M on more and more snapshots (flights that start in the air)
  eagle) COMMIT=63bc627;;  # 60M easy steps (whole flights, a battery that hardly drops, simpler scoring), then 20M with everything real
  *) echo "unknown recipe '$recipe': condor or eagle" >&2; exit 2;;
esac
[ ! -e "$DIR" ] || { echo "$DIR exists already: move it away first" >&2; exit 1; }
mkdir "$DIR"

CODE=$OUT/code-$COMMIT
rm -rf "$CODE"; mkdir -p "$CODE"
git archive "$COMMIT" nn sim pid firmware | tar x -C "$CODE"
train() { (cd "$CODE" && "$PY" -W ignore -m nn.rl_pilot train --seed "$seed" "$@") >> "$LOG" 2>&1; }

{ echo "recipe $recipe, seed $seed, trained on $COMMIT, examined on $(git describe --always --dirty)"; uname -srm
  "$PY" -c 'import importlib.metadata as m; print("\n".join(sorted({d.metadata["Name"] + "==" + d.version for d in m.distributions()}, key=str.lower)))'
} > "$DIR/env.txt"

echo "training $N on commit $COMMIT, progress in $LOG"
case "$recipe" in
  condor) train --progressive --policy "$NET" --steps 5e7;;
  eagle) train --easy --policy "$DIR/$N-easy.zip" --steps 6e7
         train --start "$DIR/$N-easy.zip" --policy "$NET" --steps 2e7;;
esac
echo "examining $N"
"$PY" -W ignore -m nn.rl_pilot accept --policy "$NET" 2>&1 | tee "$DIR/accept.txt"
