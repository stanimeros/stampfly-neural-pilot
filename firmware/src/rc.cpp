/*
 * MIT License
 *
 * Copyright (c) 2024 Kouhei Ito
 * Copyright (c) 2024 M5Stack
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// Radio link: RoboLink over BLE (see docs/robolink-protocol.md at the repo root).
// Replaces the stock ESP-NOW joystick link. The flight code still reads Stick[],
// which this file holds fixed at "auto altitude, sticks centred"; flying is driven
// by the mission requests in mission.cpp instead of sticks.

#include "rc.hpp"
#include <Arduino.h>
#include <NimBLEDevice.h>
#include <esp_mac.h>
#include "flight_control.hpp"
#include "mission.hpp"
#include "blackbox.hpp"

#define RL_SERVICE_UUID "6e0f0000-7a1c-4b2e-9c3d-52a1f0e4b7d1"
#define RL_INFO_UUID    "6e0f0001-7a1c-4b2e-9c3d-52a1f0e4b7d1"
#define RL_CMD_UUID     "6e0f0002-7a1c-4b2e-9c3d-52a1f0e4b7d1"
#define RL_TELEM_UUID   "6e0f0003-7a1c-4b2e-9c3d-52a1f0e4b7d1"
#define RL_LOG_UUID     "6e0f0004-7a1c-4b2e-9c3d-52a1f0e4b7d1"

#define LINK_TIMEOUT_MS 500  // no heartbeat for this long = link lost = auto land

// Manual sticks "s:x,y,z[,r]", each -1..1 (x right, y forward, z up, r turn right; r optional).
// Stick feel: the one knob. The flight code tilts 36 deg at Stick = 1, so 0.32 asks for 11.5 deg at full
// stick and 3.6 deg at half (expo: half the curve is cubic, so small inputs stay gentle). The drone reaches
// about 60% of that while moving. Raise for harder, lower for softer.
// Tried: 0.14 too slow to react; 0.26 could not stop a sideways drift (black box flight 4, 2026-12-14).
#define STICK_TILT_SCALE 0.32f
#define STICK_EXPO       0.5f
// Auto altitude: the target moves 0.4 m/s * Stick, so 0.75 = 0.3 m/s on the up/down buttons
// (keep it above the stock 0.2 dead band).
#define STICK_CLIMB_SCALE 0.75f
// STICK_ROLL_SIGN / STICK_PITCH_SIGN live in rc.hpp
#define LOG_LINE_LEN    120
#define LOG_QUEUE_LEN   24

// Kept for the stock code that still references them
volatile uint16_t Connect_flag = 0;
volatile uint8_t MyMacAddr[6];
volatile uint8_t Rc_err_flag = 0;
volatile float Stick[16];
volatile float Stick_input[3];
volatile uint8_t Recv_MAC[3];

static volatile uint32_t Last_heartbeat_ms = 0;
static volatile bool Ble_connected         = false;
static NimBLECharacteristic *Telem_char    = nullptr;
static NimBLECharacteristic *Log_char      = nullptr;
static QueueHandle_t Log_queue             = nullptr;

// Manifest: keep it under 512 bytes, the BLE limit for one attribute value (NimBLE silently
// refuses longer values and the app then reads an empty manifest).
static const char *MANIFEST =
    "{\"v\":1,\"type\":\"stampfly\",\"name\":\"StampFly\",\"fw\":\"" FW_VERSION "\","
    "\"heartbeat_ms\":50,\"failsafe_ms\":500,\"sticks\":true,"
    "\"controls\":["
    "{\"id\":\"takeoff\",\"label\":\"Hop\",\"kind\":\"tap\"},"
    "{\"id\":\"land\",\"label\":\"Land\",\"kind\":\"tap\",\"style\":\"warn\"},"
    "{\"id\":\"roll\",\"label\":\"Roll\",\"kind\":\"tap\"},"
    "{\"id\":\"kill\",\"label\":\"Kill\",\"kind\":\"hold\",\"style\":\"danger\"}]}";

void link_log(char level, const char *fmt, ...) {
    char line[LOG_LINE_LEN];
    line[0] = level;
    line[1] = '|';
    va_list args;
    va_start(args, fmt);
    vsnprintf(line + 2, sizeof(line) - 2, fmt, args);
    va_end(args);
    USBSerial.printf("%s\r\n", line);
    blackbox_event(line);
    if (Log_queue) xQueueSend(Log_queue, line, 0);  // never block the flight loop
}

static void handle_command(const std::string &cmd) {
    Last_heartbeat_ms = millis();
    if (cmd == "hb") return;
    if (cmd.rfind("s:", 0) == 0) {
        float x = 0, y = 0, z = 0, r = 0;
        if (sscanf(cmd.c_str() + 2, "%f,%f,%f,%f", &x, &y, &z, &r) < 3) return;
        x = constrain(x, -1.0f, 1.0f);
        y = constrain(y, -1.0f, 1.0f);
        z = constrain(z, -1.0f, 1.0f);
        r = constrain(r, -1.0f, 1.0f);
        // Sticks act while flying. While landing, tilt and turn still steer (v4 flight 7 drifted into a wall during an
        // auto land with the sticks ignored); up/down does not, the landing owns the descent.
        if (Mode != FLIGHT_MODE && Mode != AUTO_LANDING_MODE) x = y = z = r = 0;
        if (Mode == AUTO_LANDING_MODE) z = 0;
        Stick_input[0] = x;
        Stick_input[1] = y;
        Stick_input[2] = z;
        Stick[AILERON]  = STICK_ROLL_SIGN * STICK_TILT_SCALE * ((1 - STICK_EXPO) * x + STICK_EXPO * x * x * x);
        Stick[ELEVATOR] = STICK_PITCH_SIGN * STICK_TILT_SCALE * ((1 - STICK_EXPO) * y + STICK_EXPO * y * y * y);
        Stick[THROTTLE] = STICK_CLIMB_SCALE * z;
        Stick[RUDDER]   = STICK_YAW_SIGN * r;
        if (x != 0 || y != 0 || z != 0 || r != 0) mission_manual_input();
        return;
    }
    if (cmd.rfind("c:", 0) == 0) {
        mission_request(cmd.substr(2).c_str());
    } else if (cmd.rfind("t:", 0) == 0) {
        mission_test_part(cmd.c_str() + 2);
    } else if (cmd.rfind("p:", 0) == 0) {
        size_t eq = cmd.find('=');
        if (eq == std::string::npos) return;
        mission_set_param(cmd.substr(2, eq - 2).c_str(), atof(cmd.substr(eq + 1).c_str()));
    } else {
        link_log('W', "unknown command '%s'", cmd.c_str());
    }
}

class ServerCallbacks : public NimBLEServerCallbacks {
    void onConnect(NimBLEServer *server, ble_gap_conn_desc *desc) override {
        Ble_connected = true;
        // 15-30 ms interval for low command latency, 2 s supervision timeout
        server->updateConnParams(desc->conn_handle, 12, 24, 0, 200);
        link_log('I', "phone connected");
    }
    void onDisconnect(NimBLEServer *server) override {
        Ble_connected     = false;
        Last_heartbeat_ms = 0;
        link_log('W', "phone disconnected");
    }
};

class CommandCallbacks : public NimBLECharacteristicCallbacks {
    void onWrite(NimBLECharacteristic *c) override {
        std::string v = c->getValue();
        handle_command(v);
    }
};

static void task_link(void *) {
    char line[LOG_LINE_LEN];
    char telem[200];
    for (;;) {
        // Telemetry at 10 Hz
        if (Ble_connected && Telem_char) {
            int n = mission_telemetry(telem, sizeof(telem));
            Telem_char->setValue((uint8_t *)telem, n);
            Telem_char->notify();
        }
        // Drain queued log lines
        while (Log_queue && xQueueReceive(Log_queue, line, 0) == pdTRUE) {
            if (Ble_connected && Log_char) {
                Log_char->setValue((uint8_t *)line, strlen(line));
                Log_char->notify();
            }
        }
        vTaskDelay(100 / portTICK_PERIOD_MS);
    }
}

void rc_init(void) {
    for (uint8_t i = 0; i < 16; i++) Stick[i] = 0.0;
    Stick[CONTROLMODE]    = ANGLECONTROL;
    Stick[ALTCONTROLMODE] = AUTO_ALT;

    Log_queue = xQueueCreate(LOG_QUEUE_LEN, LOG_LINE_LEN);

    uint8_t mac[6];
    esp_read_mac(mac, ESP_MAC_WIFI_STA);
    memcpy((void *)MyMacAddr, mac, 6);
    char name[24];
    snprintf(name, sizeof(name), "StampFly-%02X%02X", mac[4], mac[5]);

    NimBLEDevice::init(name);
    NimBLEDevice::setPower(ESP_PWR_LVL_P9);
    NimBLEDevice::setMTU(247);

    NimBLEServer *server = NimBLEDevice::createServer();
    server->setCallbacks(new ServerCallbacks());
    NimBLEService *svc = server->createService(RL_SERVICE_UUID);

    NimBLECharacteristic *info = svc->createCharacteristic(RL_INFO_UUID, NIMBLE_PROPERTY::READ);
    info->setValue(std::string(MANIFEST));

    NimBLECharacteristic *cmd =
        svc->createCharacteristic(RL_CMD_UUID, NIMBLE_PROPERTY::WRITE | NIMBLE_PROPERTY::WRITE_NR);
    cmd->setCallbacks(new CommandCallbacks());

    Telem_char = svc->createCharacteristic(RL_TELEM_UUID, NIMBLE_PROPERTY::NOTIFY);
    Log_char   = svc->createCharacteristic(RL_LOG_UUID, NIMBLE_PROPERTY::NOTIFY);
    svc->start();

    NimBLEAdvertising *adv = NimBLEDevice::getAdvertising();
    adv->addServiceUUID(RL_SERVICE_UUID);
    adv->setScanResponse(true);
    adv->start();

    xTaskCreatePinnedToCore(task_link, "TaskLink", 1024 * 6, NULL, 1, NULL, 0);
    USBSerial.printf("RoboLink BLE advertising as %s\r\n", name);
}

// Called from the 400 Hz loop while flying
uint8_t rc_isconnected(void) {
    uint32_t last = Last_heartbeat_ms;
    return Ble_connected && last != 0 && (millis() - last) < LINK_TIMEOUT_MS;
}

void send_peer_info(void) {
}

void rc_end(void) {
}

void rc_demo() {
}
