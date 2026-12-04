#include <stdio.h>
#include <math.h>
#include <assert.h>
#include "vision_rx.h"
#include "vision_landing.h"

/* Mô phỏng đơn giản UAV hạ cánh từ (pos_N = +1.2 m, pos_E = -0.8 m, alt = 150 cm) */
int main(void) {
    VisionLanding_t vl;
    VisionLanding_Init(&vl);
    VisionLanding_BeginLanding(&vl, 150.0f);

    float true_N = 1.2f, true_E = -0.8f;
    float vel_N = 0.0f, vel_E = 0.0f;
    float alt_cm = 150.0f, vz_cms = 0.0f;
    float yaw_deg = 25.0f; /* thử UAV xoay lệch 25 độ so với hướng Bắc */
    float dt = 0.002f;     /* 500 Hz */

    VisionLandingOut_t out = {0};

    for (int step = 0; step < 5000; step++) { /* tối đa 10 giây */
        uint32_t now_ms = (uint32_t)(step * 2);

        /* Mô phỏng động học đơn giản theo target_pitch / target_roll */
        float cy = cosf(yaw_deg * 0.0174532925f);
        float sy = sinf(yaw_deg * 0.0174532925f);
        float pitch_rad = out.target_pitch * 0.0174532925f;
        float roll_rad  = out.target_roll  * 0.0174532925f;

        /* Gia tốc ngang trong Earth frame (xấp xỉ góc nhỏ) */
        float acc_body_x = 9.81f * pitch_rad;
        float acc_body_y = 9.81f * roll_rad;
        float acc_N = acc_body_x * cy - acc_body_y * sy;
        float acc_E = acc_body_x * sy + acc_body_y * cy;

        /* Tích phân vị trí thật + mô phỏng lực cản không khí nhẹ */
        vel_N += (acc_N - 0.5f * vel_N) * dt;
        vel_E += (acc_E - 0.5f * vel_E) * dt;
        true_N += vel_N * dt;
        true_E += vel_E * dt;

        /* Mô phỏng độ cao hạ dần theo target_alt_cm */
        float err_alt = out.target_alt_cm - alt_cm;
        vz_cms = 2.0f * err_alt;
        if (vz_cms > 50.0f) vz_cms = 50.0f;
        if (vz_cms < -50.0f) vz_cms = -50.0f;
        alt_cm += vz_cms * dt;
        if (alt_cm < 0.0f) { alt_cm = 0.0f; vz_cms = 0.0f; }

        /* IMU giả lập theo quy ước Estimate_Position_GPS_Kalman:
           ax_frd = -acc_body_x / 9.81, ay_frd = +acc_body_y / 9.81 (vì ay_frd = -ay) */
        float ax_imu = -acc_body_x / 9.81f;
        float ay_imu =  acc_body_y / 9.81f;
        float az_imu =  0.0f;

        /* 1. Kalman Predict 500 Hz */
        VisionLanding_Predict(&vl, ax_imu, ay_imu, az_imu, 0.0f, 0.0f, yaw_deg, dt);

        /* 2. Gói thị giác ArUco mỗi 33 ms (~30 Hz) */
        if (step % 16 == 0) {
            /* Vị trí marker tương đối trong Earth: (-true_N, -true_E) -> xoay về Body FRD */
            float dx_e = -true_N;
            float dy_e = -true_E;
            float x_b =  dx_e * cy + dy_e * sy;
            float y_b = -dx_e * sy + dy_e * cy;

            VisionPacket_t pkt = {
                .flags = VISION_FLAG_VALID | VISION_FLAG_CALIBRATED,
                .seq = (uint16_t)(step / 16),
                .t_ms = now_ms,
                .age_ms = 12,
                .x = x_b,
                .y = y_b,
                .z = (alt_cm > 10.0f) ? (alt_cm / 100.0f) : 0.10f,
                .reproj_px = 0.45f,
                .marker_id = 1,
                .rx_tick_ms = now_ms
            };
            VisionLanding_OnPacket(&vl, &pkt, 0.0f, 0.0f, yaw_deg, now_ms);
        }

        /* 3. Điều khiển PID nối tầng (250 Hz hoặc 500 Hz) */
        if (step % 2 == 0) {
            VisionLanding_Step(&vl, yaw_deg, alt_cm, vz_cms, alt_cm * 10.0f, now_ms, dt * 2.0f, &out);
        }

        if (out.disarm_ready) {
            printf("TOUCHDOWN at t=%.2fs | true=(%.3f, %.3f) m | est=(%.3f, %.3f) m | alt=%.1f cm\n",
                   now_ms / 1000.0f, true_N, true_E, vl.kf_N.pos, vl.kf_E.pos, alt_cm);
            break;
        }
    }

    float err_xy = sqrtf(true_N * true_N + true_E * true_E);
    printf("Final XY error = %.2f cm | accepted=%u | rejected_gate=%u\n",
           err_xy * 100.0f, vl.accepted_cnt, vl.rejected_gate);
    assert(out.disarm_ready == 1);
    assert(err_xy < 0.08f); /* sai số chạm đất < 8 cm */
    printf("PASS test_vision_landing\n");
    return 0;
}
