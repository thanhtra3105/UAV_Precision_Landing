"""Phân tích file log CSV từ main.py để điền trực tiếp Bảng 4.3, 4.4, 4.5, 4.6 trong báo cáo.

Ví dụ:
  python3 analyze_logs.py exp_0.5m.csv exp_1.0m.csv exp_1.5m.csv exp_2.0m.csv
"""
import csv
import sys
import numpy as np


def analyze_file(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    if not rows:
        print(f"[!] File rỗng: {path}")
        return

    n_total = len(rows)
    valid_rows = [r for r in rows if int(r["valid"]) == 1]
    n_valid = len(valid_rows)
    det_rate = 100.0 * n_valid / n_total

    loop_ms = np.array([float(r["loop_ms"]) for r in rows])
    detect_ms = np.array([float(r["detect_ms"]) for r in rows])
    remap_ms = np.array([float(r["remap_ms"]) for r in rows])
    pnp_ms = np.array([float(r["pnp_ms"]) for r in rows])
    age_ms = np.array([float(r["age_ms"]) for r in rows])
    fps = 1000.0 / np.mean(loop_ms) if np.mean(loop_ms) > 0 else 0.0

    print(f"\n=== {path} ===")
    print(f"Tổng khung: {n_total} | Hợp lệ: {n_valid} ({det_rate:.1f}%) | FPS TB: {fps:.1f}")

    if n_valid > 0:
        xc = np.array([float(r["xc"]) for r in valid_rows]) * 100.0  # cm
        yc = np.array([float(r["yc"]) for r in valid_rows]) * 100.0
        zc = np.array([float(r["zc"]) for r in valid_rows]) * 100.0
        reproj = np.array([float(r["reproj_px"]) for r in valid_rows])
        ambig = sum(1 for r in valid_rows if float(r["ambig_ratio"]) < 1.5)

        print(f"[E2/E3] x (cm): mean={np.mean(xc):+.2f}, std={np.std(xc, ddof=1) if n_valid>1 else 0:.2f}")
        print(f"        y (cm): mean={np.mean(yc):+.2f}, std={np.std(yc, ddof=1) if n_valid>1 else 0:.2f}")
        print(f"        z (cm): mean={np.mean(zc):+.2f}, std={np.std(zc, ddof=1) if n_valid>1 else 0:.2f}")
        print(f"[E4]    reproj TB={np.mean(reproj):.2f} px | tỷ lệ nhập nhằng={100.0*ambig/n_valid:.1f}%")

    print("[E5]    Thời gian xử lý (ms) -> TB / P95 / Max:")
    for name, arr in [("remap", remap_ms), ("detect", detect_ms), ("pnp", pnp_ms),
                      ("loop", loop_ms), ("age", age_ms)]:
        print(f"        {name:6s}: {np.mean(arr):6.2f} / {np.percentile(arr, 95):6.2f} / {np.max(arr):6.2f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Dùng: python3 analyze_logs.py <file1.csv> [file2.csv ...]")
        sys.exit(1)
    for p in sys.argv[1:]:
        analyze_file(p)
