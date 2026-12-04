/*
 * vision_landing.c
 *
 * Triển khai dung hợp Kalman 3 trạng thái (IMU + ArUco) và điều khiển PID nối tầng
 * cho chế độ hạ cánh chính xác MODE_LANDING trên STM32.
 */

#include "vision_landing.h"
#include <math.h>
#include <string.h>

#ifndef DEG_TO_RAD
#define DEG_TO_RAD 0.017453292519943295f
#endif

static float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

#ifdef VISION_STANDALONE_TEST
static void PID_Init(PIDController_t *pid, float kp, float ki, float kd, float alpha) {
    pid->kp = kp; pid->ki = ki; pid->kd = kd;
    pid->preE = 0.0f; pid->preI = 0.0f; pid->preD = 0.0f;
    pid->alphaD = alpha; pid->iMin = -200.0f; pid->iMax = 200.0f;
}
static void PID_SetIntegralLimits(PIDController_t *pid, float iMin, float iMax) {
    pid->iMin = iMin; pid->iMax = iMax;
}
static void PID_Reset(PIDController_t *pid) {
    pid->preE = 0.0f; pid->preI = 0.0f; pid->preD = 0.0f;
}
static float PID_Calculate(PIDController_t *pid, float error, float dt) {
    if (dt <= 0.0f) return 0.0f;
    float P = pid->kp * error;
    pid->preI = clampf(pid->preI + pid->ki * (error + pid->preE) * dt * 0.5f, pid->iMin, pid->iMax);
    float rawD = pid->kd * (error - pid->preE) / dt;
    float D = pid->alphaD * rawD + (1.0f - pid->alphaD) * pid->preD;
    pid->preE = error;
    pid->preD = D;
    return P + pid->preI + D;
}
#endif

/* ================= BỘ LỌC KALMAN 3 TRẠNG THÁI [pos, vel, bias] ================= */

static void KalmanVision_Init(KalmanVision1D_t *kf, float q_accel, float q_bias) {
    memset(kf, 0, sizeof *kf);
    kf->Q_accel = q_accel;
    kf->Q_bias  = q_bias;
    for (int i = 0; i < 3; i++) {
        kf->P[i][i] = 1.0f;
    }
}

/* Tương tự KalmanGPS_Predict trong kalman_gps.c */
static void KalmanVision_Predict(KalmanVision1D_t *kf, float accel_earth, float dt) {
    float acc = accel_earth - kf->bias;

    kf->pos += kf->vel * dt + 0.5f * acc * dt * dt;
    kf->vel += acc * dt;

    float F[3][3] = {
        { 1.0f, dt,   -0.5f * dt * dt },
        { 0.0f, 1.0f, -dt },
        { 0.0f, 0.0f,  1.0f }
    };

    float FP[3][3] = { {0} };
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
                FP[i][j] += F[i][k] * kf->P[k][j];
            }
        }
    }

    float Pnew[3][3] = { {0} };
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
                Pnew[i][j] += FP[i][k] * F[j][k];
            }
        }
    }

    /* Mô hình nhiễu trắng liên tục (CWNA) */
    float dt2 = dt * dt;
    float dt3 = dt2 * dt;
    Pnew[0][0] += (1.0f / 3.0f) * dt3 * kf->Q_accel;
    Pnew[0][1] += 0.5f * dt2 * kf->Q_accel;
    Pnew[1][0] += 0.5f * dt2 * kf->Q_accel;
    Pnew[1][1] += dt * kf->Q_accel;
    Pnew[2][2] += kf->Q_bias * dt;

    for (int i = 0; i < 3; i++) {
        for (int j = i + 1; j < 3; j++) {
            float sym = 0.5f * (Pnew[i][j] + Pnew[j][i]);
            Pnew[i][j] = sym;
            Pnew[j][i] = sym;
        }
    }
    memcpy(kf->P, Pnew, sizeof(Pnew));
}

/* Update vô hướng (chỉ đo vị trí H = [1 0 0]), gating 3-sigma và dạng Joseph */
static int KalmanVision_UpdatePos(KalmanVision1D_t *kf, float z_meas, float r_pos, float gate_chi2) {
    float y = z_meas - kf->pos;
    float S = kf->P[0][0] + r_pos;
    if (S < 1e-6f) return 0;

    /* Loại ngoại lai (gating) */
    if ((y * y) / S > gate_chi2) {
        return 0;
    }

    float K[3] = {
        kf->P[0][0] / S,
        kf->P[1][0] / S,
        kf->P[2][0] / S
    };

    kf->pos  += K[0] * y;
    kf->vel  += K[1] * y;
    kf->bias += K[2] * y;

    /* Dạng Joseph: P = (I - K*H)*P*(I - K*H)^T + K*R*K^T */
    float A[3][3] = {
        { 1.0f - K[0], 0.0f, 0.0f },
        {      - K[1], 1.0f, 0.0f },
        {      - K[2], 0.0f, 1.0f }
    };

    float AP[3][3] = { {0} };
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            AP[i][j] = A[i][0] * kf->P[0][j] + A[i][1] * kf->P[1][j] + A[i][2] * kf->P[2][j];
        }
    }

    float P_new[3][3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            float apa = AP[i][0] * A[j][0] + AP[i][1] * A[j][1] + AP[i][2] * A[j][2];
            float krk = K[i] * K[j] * r_pos;
            P_new[i][j] = apa + krk;
        }
    }

    for (int i = 0; i < 3; i++) {
        for (int j = i + 1; j < 3; j++) {
            float sym = 0.5f * (P_new[i][j] + P_new[j][i]);
            P_new[i][j] = sym;
            P_new[j][i] = sym;
        }
        if (P_new[i][i] < 1e-6f) P_new[i][i] = 1e-6f;
    }
    memcpy(kf->P, P_new, sizeof(P_new));
    return 1;
}

/* ================= HÀM CHÍNH VISION LANDING ================= */

void VisionLanding_Init(VisionLanding_t *vl) {
    memset(vl, 0, sizeof *vl);
    KalmanVision_Init(&vl->kf_N, VISION_Q_ACCEL, VISION_Q_BIAS);
    KalmanVision_Init(&vl->kf_E, VISION_Q_ACCEL, VISION_Q_BIAS);

    /* Gain PID cho ArUco (chính xác cao hơn GPS -> Kp vị trí có thể cao hơn GPS) */
    PID_Init(&vl->pid_pos_N, 1.1f, 0.0f, 0.0f, 0.2f);
    PID_Init(&vl->pid_pos_E, 1.1f, 0.0f, 0.0f, 0.2f);

    PID_Init(&vl->pid_vel_N, 4.5f, 0.1f, 0.12f, 0.2f);
    PID_SetIntegralLimits(&vl->pid_vel_N, -5.0f, 5.0f);
    PID_Init(&vl->pid_vel_E, 4.5f, 0.1f, 0.12f, 0.2f);
    PID_SetIntegralLimits(&vl->pid_vel_E, -5.0f, 5.0f);
}

void VisionLanding_BeginLanding(VisionLanding_t *vl, float current_alt_cm) {
    PID_Reset(&vl->pid_pos_N);
    PID_Reset(&vl->pid_pos_E);
    PID_Reset(&vl->pid_vel_N);
    PID_Reset(&vl->pid_vel_E);
    vl->target_alt_cm     = current_alt_cm;
    vl->touchdown_tick_ms = 0;
    vl->disarm_ready      = 0;
}

void VisionLanding_Predict(VisionLanding_t *vl,
                           float ax, float ay, float az,
                           float roll_deg, float pitch_deg, float yaw_deg,
                           float dt_val) {
    /* Đồng bộ quy ước trục với Estimate_Position_GPS_Kalman trong pos_hold.c */
    float ax_frd = ax;
    float ay_frd = -ay;
    float az_frd = -az;

    float cy = cosf(yaw_deg * DEG_TO_RAD);
    float sy = sinf(yaw_deg * DEG_TO_RAD);
    float cp = cosf(pitch_deg * DEG_TO_RAD);
    float sp = sinf(pitch_deg * DEG_TO_RAD);
    float cr = cosf(roll_deg * DEG_TO_RAD);
    float sr = sinf(roll_deg * DEG_TO_RAD);

    float ax_earth = cy * cp * ax_frd + (-cy * sp * sr - sy * cr) * ay_frd
                   + (-cy * sp * cr + sy * sr) * az_frd;
    float ay_earth = sy * cp * ax_frd + (-sy * sp * sr + cy * cr) * ay_frd
                   + (-sy * sp * cr - cy * sr) * az_frd;

    ax_earth *= -9.81f;
    ay_earth *= -9.81f;

    const float ALPHA = 0.25f;
    vl->ax_filt += ALPHA * (ax_earth - vl->ax_filt);
    vl->ay_filt += ALPHA * (ay_earth - vl->ay_filt);

    KalmanVision_Predict(&vl->kf_N, vl->ax_filt, dt_val);
    KalmanVision_Predict(&vl->kf_E, vl->ay_filt, dt_val);
}

void VisionLanding_OnPacket(VisionLanding_t *vl, const VisionPacket_t *pkt,
                            float roll_deg, float pitch_deg, float yaw_deg,
                            uint32_t now_ms) {
    if ((pkt->flags & VISION_FLAG_VALID) == 0) return;
    if ((pkt->flags & VISION_FLAG_CALIBRATED) == 0) return;
    if (pkt->age_ms > VISION_MAX_AGE_MS) return;
    if (pkt->z < 0.05f || pkt->z > 8.0f) return;

    /* 1. Bù nghiêng từ hệ thân FRD -> hệ ngang bằng Roll/Pitch: R_y(pitch) * R_x(roll) * p_body */
    float cr = cosf(roll_deg * DEG_TO_RAD);
    float sr = sinf(roll_deg * DEG_TO_RAD);
    float cp = cosf(pitch_deg * DEG_TO_RAD);
    float sp = sinf(pitch_deg * DEG_TO_RAD);

    /* R_x(phi) * [x, y, z]^T */
    float x1 = pkt->x;
    float y1 = cr * pkt->y - sr * pkt->z;
    float z1 = sr * pkt->y + cr * pkt->z;

    /* R_y(theta) * [x1, y1, z1]^T */
    float x_h = cp * x1 + sp * z1;
    float y_h = y1;
    float z_h = -sp * x1 + cp * z1;
    if (z_h < 0.05f) z_h = pkt->z;

    /* 2. Xoay theo Yaw sang hệ Earth (North, East) và đổi dấu để lấy vị trí UAV so với Marker (0,0) */
    float cy = cosf(yaw_deg * DEG_TO_RAD);
    float sy = sinf(yaw_deg * DEG_TO_RAD);

    float dx_marker_earth = x_h * cy - y_h * sy;
    float dy_marker_earth = x_h * sy + y_h * cy;

    float meas_N = -dx_marker_earth;
    float meas_E = -dy_marker_earth;

    vl->meas_N = meas_N;
    vl->meas_E = meas_E;
    vl->z_vision_m = z_h;

    if (!vl->initialized) {
        vl->kf_N.pos = meas_N;
        vl->kf_N.vel = 0.0f;
        vl->kf_E.pos = meas_E;
        vl->kf_E.vel = 0.0f;
        vl->initialized = 1;
        vl->last_valid_ms = now_ms;
        vl->marker_healthy = 1;
        return;
    }

    /* 3. Bù trễ ảnh: p(t) ≈ p(t - tau) + v * tau */
    float tau_s = (float)(pkt->age_ms + VISION_TX_DELAY_MS) * 0.001f;
    float z_corr_N = meas_N + vl->kf_N.vel * tau_s;
    float z_corr_E = meas_E + vl->kf_E.vel * tau_s;

    /* 4. Phương sai đo R thích nghi theo độ cao z_h */
    float sigma_xy = (z_h / VISION_FOCAL_PX) * VISION_SIGMA_U_PX;
    float r_pos = sigma_xy * sigma_xy + VISION_R_FLOOR;
    if (pkt->flags & VISION_FLAG_AMBIGUOUS) {
        r_pos *= 4.0f;
    }

    /* 5. Cập nhật Kalman (có gating 3-sigma) */
    int okN = KalmanVision_UpdatePos(&vl->kf_N, z_corr_N, r_pos, VISION_GATE_CHI2);
    int okE = KalmanVision_UpdatePos(&vl->kf_E, z_corr_E, r_pos, VISION_GATE_CHI2);

    if (okN || okE) {
        vl->last_valid_ms = now_ms;
        vl->marker_healthy = 1;
        vl->accepted_cnt++;
    } else {
        vl->rejected_gate++;
    }
}

void VisionLanding_Step(VisionLanding_t *vl,
                        float yaw_deg,
                        float current_alt_cm,
                        float current_vz_cms,
                        float mtf_dist_mm,
                        uint32_t now_ms,
                        float dt_val,
                        VisionLandingOut_t *out) {
    uint8_t healthy = (vl->initialized && (now_ms - vl->last_valid_ms) <= VISION_LOST_TIMEOUT_MS);
    vl->marker_healthy = healthy;
    out->marker_healthy = healthy;

    if (healthy) {
        /* 1. PID vòng ngoài: Vị trí (target = 0,0) -> Vận tốc mục tiêu */
        float err_N = 0.0f - vl->kf_N.pos;
        float err_E = 0.0f - vl->kf_E.pos;

        float target_vx = clampf(PID_Calculate(&vl->pid_pos_N, err_N, dt_val),
                                 -VISION_MAX_VEL_XY, VISION_MAX_VEL_XY);
        float target_vy = clampf(PID_Calculate(&vl->pid_pos_E, err_E, dt_val),
                                 -VISION_MAX_VEL_XY, VISION_MAX_VEL_XY);

        /* 2. PID vòng trong: Vận tốc -> Góc nghiêng hệ Earth */
        float err_vx = target_vx - vl->kf_N.vel;
        float err_vy = target_vy - vl->kf_E.vel;

        float out_earth_x = PID_Calculate(&vl->pid_vel_N, err_vx, dt_val);
        float out_earth_y = PID_Calculate(&vl->pid_vel_E, err_vy, dt_val);

        /* 3. Xoay Earth -> Body (khớp Run_XY_Controller trong pos_hold.c) */
        float cy = cosf(yaw_deg * DEG_TO_RAD);
        float sy = sinf(yaw_deg * DEG_TO_RAD);

        out->target_pitch = clampf( out_earth_x * cy + out_earth_y * sy, -VISION_MAX_ANGLE_DEG, VISION_MAX_ANGLE_DEG);
        out->target_roll  = clampf(-out_earth_x * sy + out_earth_y * cy, -VISION_MAX_ANGLE_DEG, VISION_MAX_ANGLE_DEG);
        out->target_vx    = target_vx;
        out->target_vy    = target_vy;

        /* 4. Chiến lược hạ độ cao: nếu đang cao (>60cm) mà lệch tâm >0.35m thì hãm hạ để căn tâm trước */
        float dist_xy = sqrtf(vl->kf_N.pos * vl->kf_N.pos + vl->kf_E.pos * vl->kf_E.pos);
        float descend_speed = 0.0f;
        if (!(current_alt_cm > 60.0f && dist_xy > VISION_CENTER_THRESH_M)) {
            descend_speed = (current_alt_cm > 50.0f) ? VISION_LAND_SPEED_FAST : VISION_LAND_SPEED_SLOW;
        }
        vl->target_alt_cm -= descend_speed * dt_val;
    } else {
        /* Mất marker quá lâu: giữ cánh phẳng và hạ nhẹ nhàng an toàn */
        out->target_pitch = 0.0f;
        out->target_roll  = 0.0f;
        out->target_vx    = 0.0f;
        out->target_vy    = 0.0f;
        vl->target_alt_cm -= VISION_LAND_SPEED_SLOW * dt_val;
    }

    if (vl->target_alt_cm < 0.0f) vl->target_alt_cm = 0.0f;
    out->target_alt_cm = vl->target_alt_cm;
    out->target_vz_cms = 0.0f; /* sẽ được tính qua PID_Alt_Pos ngoài flight_control.c */

    /* 5. Kiểm tra chạm đất (Touchdown) */
    if (mtf_dist_mm <= 300.0f && fabsf(current_vz_cms) < 5.0f) {
        if (vl->touchdown_tick_ms == 0) {
            vl->touchdown_tick_ms = now_ms;
        } else if ((now_ms - vl->touchdown_tick_ms) > 400u) {
            vl->disarm_ready = 1;
        }
    } else {
        vl->touchdown_tick_ms = 0;
    }
    out->disarm_ready = vl->disarm_ready;
}
