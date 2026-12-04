#ifndef VISION_RX_H
#define VISION_RX_H
#include <stdint.h>

#define VISION_FLAG_VALID      0x01u
#define VISION_FLAG_CALIBRATED 0x02u
#define VISION_FLAG_AMBIGUOUS  0x04u

typedef struct {
    uint8_t  flags;
    uint16_t seq;
    uint32_t t_ms;        /* thời điểm chụp trên Pi (ms) */
    uint16_t age_ms;      /* tuổi dữ liệu lúc gửi (ms) */
    float    x, y, z;     /* hệ camera (m): x phải ảnh, y xuống ảnh, z trước camera */
    float    reproj_px;
    uint16_t marker_id;
    uint32_t rx_tick_ms;  /* thời điểm FC nhận xong gói */
} VisionPacket_t;

typedef struct {
    uint8_t  state;
    uint8_t  idx;
    uint8_t  buf[28];
    uint16_t last_seq;
    uint8_t  have_seq;
    uint32_t good, crc_err, seq_gap;
    VisionPacket_t pkt;
} VisionRx_t;

void VisionRx_Init(VisionRx_t *rx);
/* Trả 1 khi vừa nhận xong một gói hợp lệ (đọc rx->pkt), ngược lại 0. */
int  VisionRx_Feed(VisionRx_t *rx, uint8_t byte, uint32_t now_ms);
#endif
