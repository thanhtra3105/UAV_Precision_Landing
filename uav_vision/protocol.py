"""Giao thức UART Pi -> STM32 (nhị phân, little-endian, 30 byte/gói).

Offset  Kích thước  Trường
0       2           đồng bộ 0xA5 0x5A
2       1           type = 1
3       1           flags (bit0 valid, bit1 calibrated, bit2 ambiguous)
4       2           seq (u16, tăng dần, tự quấn)
6       4           t_ms: thời gian của Pi (ms từ lúc chạy chương trình)
10      2           age_ms: tuổi của phép đo = (lúc gửi) - (lúc chụp), ms
12      12          x, y, z (float32, mét, hệ thân FRD: vector từ drone đến tâm marker,
                    CHƯA bù nghiêng -> FC bù bằng roll/pitch)
24      2           reproj (u16, đơn vị 0.01 px)
26      2           marker_id (u16)
28      2           CRC-16/CCITT-FALSE trên byte [2..27], little-endian

Ở 30 Hz: 900 B/s, rất thấp so với giới hạn ~11.5 kB/s của 115200 bps.
"""
import struct

SYNC = b"\xA5\x5A"
TYPE_VISION = 1
FLAG_VALID, FLAG_CALIBRATED, FLAG_AMBIGUOUS = 1, 2, 4
_BODY = struct.Struct("<BBHIH3fHH")   # 26 byte
FRAME_LEN = 2 + _BODY.size + 2        # 30


def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def encode(seq, t_ms, age_ms, flags, x, y, z, reproj_px, marker_id) -> bytes:
    body = _BODY.pack(TYPE_VISION, flags & 0xFF, seq & 0xFFFF, int(t_ms) & 0xFFFFFFFF,
                      min(max(int(age_ms), 0), 0xFFFF), float(x), float(y), float(z),
                      min(max(int(round(reproj_px * 100)), 0), 0xFFFF), int(marker_id) & 0xFFFF)
    return SYNC + body + struct.pack("<H", crc16_ccitt(body))


def decode(frame: bytes):
    """Dùng cho kiểm thử trên Pi/PC. Trả về dict hoặc None nếu sai khung/CRC."""
    if len(frame) != FRAME_LEN or frame[:2] != SYNC:
        return None
    body = frame[2:28]
    if struct.unpack("<H", frame[28:30])[0] != crc16_ccitt(body):
        return None
    typ, flags, seq, t_ms, age, x, y, z, rp, mid = _BODY.unpack(body)
    return dict(type=typ, flags=flags, valid=bool(flags & FLAG_VALID),
                calibrated=bool(flags & FLAG_CALIBRATED), ambiguous=bool(flags & FLAG_AMBIGUOUS),
                seq=seq, t_ms=t_ms, age_ms=age, x=x, y=y, z=z, reproj_px=rp / 100.0, marker_id=mid)
