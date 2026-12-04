/*
 * vision_landing.h
 *
 * Bộ lọc Kalman 3 trạng thái [pos, vel, bias] dung hợp IMU + ArUco
 * và bộ điều khiển PID nối tầng cho chế độ hạ cánh chính xác (MODE_LANDING).
 */

#ifndef VISION_LANDING_H
#define VISION_LANDING_H

#include <stdint.h>
#include "vision_rx.h"

#ifdef VISION_STANDALONE_TEST
typedef struct {
    float kp, ki, kd;
    float preE, preI, preD, alphaD;
    float iMin, iMax;
} PIDController_t;
#else
#include "pid_controller.h"
#endif

/* ================= THAM SỐ CẤU HÌNH ================= */
#define VISION_FOCAL_PX          562.3f   /* fx từ camera_calibration.npz (1280x720) */
#define VISION_SIGMA_U_PX        1.5f     /* độ lệch chuẩn nhiễu góc (px) */
#define VISION_R_FLOOR           0.0004f  /* sàn phương sai đo (0.02m)^2 */
#define VISION_GATE_CHI2         9.0f     /* ngưỡng gating 3-sigma */
#define VISION_MAX_AGE_MS        250u     /* bỏ gói quá cũ */
#define VISION_TX_DELAY_MS       3u       /* trễ truyền UART 30B @ 115200 bps (~2.6ms) */
#define VISION_LOST_TIMEOUT_MS   800u     /* thời gian tối đa duy trì dự đoán khi mất marker */

#define VISION_Q_ACCEL           2.8f     /* giống KalmanGPS_Init */
#define VISION_Q_BIAS            0.001f

#define VISION_MAX_VEL_XY        1.0f     /* m/s (giới hạn tốc độ tiếp cận marker) */
#define VISION_MAX_ANGLE_DEG     12.0f    /* độ nghiêng tối đa khi hạ cánh */
#define VISION_LAND_SPEED_FAST   35.0f    /* cm/s khi z > 50 cm */
#define VISION_LAND_SPEED_SLOW   18.0f    /* cm/s khi z <= 50 cm */
#define VISION_CENTER_THRESH_M   0.35f    /* nếu lệch ngang > 0.35m ở độ cao > 0.6m -> hãm hạ độ cao để căn tâm */

/* ================= CẤU TRÚC KALMAN 3 TRẠNG THÁI ================= */
typedef struct {
    float pos;      /* vị trí UAV tương đối so với tâm marker (m), marker = 0 */
    float vel;      /* vận tốc (m/s) */
    float bias;     /* bias gia tốc IMU (m/s^2) */
    float P[3][3];
    float Q_accel;
    float Q_bias;
} KalmanVision1D_t;

/* ================= TRẠNG THÁI & ĐẦU RA HẠ CÁNH ================= */
typedef struct {
    KalmanVision1D_t kf_N;      /* trục North (X Earth) */
    KalmanVision1D_t kf_E;      /* trục East  (Y Earth) */

    float ax_filt, ay_filt;     /* gia tốc Earth đã lọc LPF */
    float meas_N, meas_E;       /* phép đo thị giác mới nhất trong Earth frame (m) */
    float z_vision_m;           /* độ cao từ thị giác đã bù nghiêng (m) */

    uint32_t last_valid_ms;     /* thời điểm nhận gói hợp lệ gần nhất */
    uint8_t  initialized;       /* 1 nếu đã khởi tạo từ ít nhất 1 gói marker */
    uint8_t  marker_healthy;    /* 1 nếu đang bám marker tốt */
    uint32_t rejected_gate;     /* số gói bị loại do gating 3-sigma */
    uint32_t accepted_cnt;      /* số gói được đưa vào Update */

    /* PID nội bộ cho hạ cánh chính xác (có thể dùng PID_Pos_X/Y, PID_Vel_X/Y của FC) */
    PIDController_t pid_pos_N;
    PIDController_t pid_pos_E;
    PIDController_t pid_vel_N;
    PIDController_t pid_vel_E;

    /* Biến cho chu trình hạ cánh */
    float    target_alt_cm;
    uint32_t touchdown_tick_ms;
    uint8_t  disarm_ready;
} VisionLanding_t;

typedef struct {
    float   target_pitch;       /* độ, đưa thẳng vào PID_Angle */
    float   target_roll;        /* độ, đưa thẳng vào PID_Angle */
    float   target_vx;          /* m/s (dùng để log) */
    float   target_vy;          /* m/s (dùng để log) */
    float   target_alt_cm;      /* cm */
    float   target_vz_cms;      /* cm/s */
    uint8_t marker_healthy;     /* 1 = đang điều khiển theo ArUco, 0 = mất marker lâu */
    uint8_t disarm_ready;       /* 1 = đã chạm đất ổn định -> chuyển MODE_DISARM */
} VisionLandingOut_t;

/* ================= HÀM GIAO TIẾP ================= */
void VisionLanding_Init(VisionLanding_t *vl);
void VisionLanding_BeginLanding(VisionLanding_t *vl, float current_alt_cm);

/* Gọi ở 500 Hz trong calculateAngle() / Task IMU */
void VisionLanding_Predict(VisionLanding_t *vl,
                           float ax, float ay, float az,
                           float roll_deg, float pitch_deg, float yaw_deg,
                           float dt_val);

/* Gọi ngay khi VisionRx_Feed() trả về 1 */
void VisionLanding_OnPacket(VisionLanding_t *vl, const VisionPacket_t *pkt,
                            float roll_deg, float pitch_deg, float yaw_deg,
                            uint32_t now_ms);

/* Gọi trong FlightMode_Execute() khi flight_mode == MODE_LANDING */
void VisionLanding_Step(VisionLanding_t *vl,
                        float yaw_deg,
                        float current_alt_cm,
                        float current_vz_cms,
                        float mtf_dist_mm,
                        uint32_t now_ms,
                        float dt_val,
                        VisionLandingOut_t *out);

#endif /* VISION_LANDING_H */
