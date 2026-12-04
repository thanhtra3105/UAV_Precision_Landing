#include <stdio.h>
#include <math.h>
#include "vision_rx.h"
int main(void){
    VisionRx_t rx; VisionRx_Init(&rx);
    int got = 0, n; unsigned c; unsigned char buf[4096]; n = 0;
    while (n < 4096 && scanf("%x", &c) == 1) buf[n++] = (unsigned char)c;
    for (int i = 0; i < n; i++) if (VisionRx_Feed(&rx, buf[i], i)) {
        got++; printf("PKT seq=%u t=%u age=%u x=%.4f y=%.4f z=%.4f rp=%.2f id=%u fl=%u\n",
            rx.pkt.seq, rx.pkt.t_ms, rx.pkt.age_ms, rx.pkt.x, rx.pkt.y, rx.pkt.z, rx.pkt.reproj_px, rx.pkt.marker_id, rx.pkt.flags);
    }
    printf("good=%u crc_err=%u seq_gap=%u\n", rx.good, rx.crc_err, rx.seq_gap);
    return 0; }
