// helper functions for attention_host.ino (kept here so the sketch builds the same on any Arduino setup)
#pragma once
#include <Arduino.h>
#include <SPI.h>
#include <Wire.h>
#include "XPowersLib.h"

#define PIN_IIC_SDA  38
#define PIN_IIC_SCL  39
#define PIN_LED      46
#define PIN_FPGA_CS  1
#define PIN_FPGA_SCK 2
#define PIN_FPGA_MISO 3
#define PIN_FPGA_MOSI 5

#define SPI_HZ 1000000          // lower this (e.g. 250000) if you ever see errors

#define ST_BUSY      0x01
#define ST_OUT_VALID 0x02
#define ST_ERR       0x04
#define ST_NEED_V    0x08
#define ST_BRIDGE    0x10

static XPowersAXP2101 PMU;

static uint16_t xfer(uint8_t a, uint8_t b) {
    digitalWrite(PIN_FPGA_CS, LOW);
    delayMicroseconds(1);
    uint8_t st = SPI.transfer(a);
    uint8_t uo = SPI.transfer(b);
    delayMicroseconds(1);
    digitalWrite(PIN_FPGA_CS, HIGH);
    delayMicroseconds(1);
    return ((uint16_t)st << 8) | uo;
}

// send a strobe; the FPGA ignores it while busy, so repeat until it was accepted
static void strobe(uint8_t op, uint8_t data) {
    for (uint32_t tries = 0; tries < 100000; tries++) {
        uint16_t r = xfer(0x80 | op, data);
        if (!((r >> 8) & (ST_BUSY | ST_BRIDGE))) return;
    }
}

// poll until idle, return status << 8 | uo
static uint16_t wait_idle() {
    for (uint32_t tries = 0; tries < 100000; tries++) {
        uint16_t r = xfer(0, 0);
        if (!((r >> 8) & (ST_BUSY | ST_BRIDGE))) return r;
    }
    return 0xFFFF;
}

static void print_pins(uint16_t r) {
    Serial.printf("%u %u 0\n", r & 0xFF, (r >> 8) & 0x0F);
}

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return 0;
}

static uint8_t buf[8][2 + 6 * 255];

static void run_heads(int sh, int kthr, int H, int N) {
    // one line per head; the laptop waits for "k" before sending the next,
    // so the USB receive buffer never overflows
    const int want = 2 * (2 + 6 * N);
    for (int h = 0; h < H; h++) {
        String line = Serial.readStringUntil('\n');
        line.trim();
        if ((int)line.length() != want) {
            Serial.printf("E head %d: got %d hex chars, expected %d\n", h, (int)line.length(), want);
            return;
        }
        for (int i = 0; i < want / 2; i++)
            buf[h][i] = (hexval(line[2 * i]) << 4) | hexval(line[2 * i + 1]);
        Serial.println("k");
    }

    uint32_t sent = 0, skipped = 0;
    uint8_t outs[8][4];
    strobe(2, sh | ((H - 1) << 3));   // CFG
    strobe(0, kthr);                   // CFG2
    strobe(7, N);                      // RUN
    for (int h = 0; h < H; h++) {
        uint8_t *p = buf[h];
        strobe(0, p[0]);
        strobe(0, p[1]);
        sent += 2;
        for (int t = 0; t < N; t++) {
            uint8_t *tok = p + 2 + 6 * t;
            strobe(0, tok[0]);
            strobe(0, tok[1]);
            sent += 2;
            uint16_t r = wait_idle();
            if ((r >> 8) & ST_NEED_V) {
                for (int j = 0; j < 4; j++) strobe(0, tok[2 + j]);
                sent += 4;
            } else {
                skipped += 4;
            }
        }
        uint16_t r = wait_idle();
        if (!((r >> 8) & ST_OUT_VALID)) {
            Serial.println("E OUT_VALID not set");
            return;
        }
        outs[h][0] = r & 0xFF;
        for (int j = 0; j < 4; j++) {          // 4 pops: the first 3 give outputs 1..3
            strobe(0, 0);
            r = wait_idle();
            if (j < 3) outs[h][j + 1] = r & 0xFF;
        }
    }
    Serial.print("O ");
    for (int h = 0; h < H; h++)
        for (int j = 0; j < 4; j++) Serial.printf("%02x", outs[h][j]);
    Serial.printf(" %lu %lu\n", (unsigned long)sent, (unsigned long)skipped);
}

