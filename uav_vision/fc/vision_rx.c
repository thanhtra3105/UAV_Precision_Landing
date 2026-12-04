#include "vision_rx.h"
#include <string.h>

static uint16_t crc16(const uint8_t *d, int n) {
    uint16_t c = 0xFFFF;
    while (n--) {
        c ^= (uint16_t)(*d++) << 8;
        for (int i = 0; i < 8; i++) {
            c = (c & 0x8000) ? (uint16_t)((c << 1) ^ 0x1021) : (uint16_t)(c << 1);
        }
    }
    return c;
}

static uint16_t u16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static uint32_t u32(const uint8_t *p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); }
static float    f32(const uint8_t *p) { uint32_t v = u32(p); float f; memcpy(&f, &v, 4); return f; }

void VisionRx_Init(VisionRx_t *rx) {
    memset(rx, 0, sizeof *rx);
}

int VisionRx_Feed(VisionRx_t *rx, uint8_t b, uint32_t now_ms) {
    switch (rx->state) {
    case 0:
        if (b == 0xA5) rx->state = 1;
        return 0;
    case 1:
        if (b == 0x5A) {
            rx->state = 2;
            rx->idx = 0;
        } else {
            rx->state = (b == 0xA5) ? 1 : 0;
        }
        return 0;
    default:
        rx->buf[rx->idx++] = b;
        if (rx->idx < 28) return 0;
        rx->state = 0;
        if (crc16(rx->buf, 26) != u16(rx->buf + 26) || rx->buf[0] != 1) {
            rx->crc_err++;
            return 0;
        }
        VisionPacket_t *p = &rx->pkt;
        p->flags      = rx->buf[1];
        p->seq        = u16(rx->buf + 2);
        p->t_ms       = u32(rx->buf + 4);
        p->age_ms     = u16(rx->buf + 8);
        p->x          = f32(rx->buf + 10);
        p->y          = f32(rx->buf + 14);
        p->z          = f32(rx->buf + 18);
        p->reproj_px  = u16(rx->buf + 22) * 0.01f;
        p->marker_id  = u16(rx->buf + 24);
        p->rx_tick_ms = now_ms;
        if (rx->have_seq && (uint16_t)(p->seq - rx->last_seq) != 1) rx->seq_gap++;
        rx->last_seq = p->seq;
        rx->have_seq = 1;
        rx->good++;
        return 1;
    }
}
