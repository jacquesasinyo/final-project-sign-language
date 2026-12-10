"""Generate multi-platform application icons (.png, .ico, .icns) from pure Python + NumPy.

Renders the Pantone TİD Studio geometric hand-landmark & viewfinder squircle with 2x
signed-distance anti-aliasing — zero external imaging binaries (ImageMagick/Pillow) required.

Outputs under `assets/icon/`:
  - tid-icon-{32,64,128,256,512}.png
  - tid-icon.ico   (Windows multi-size PNG-packed ICO: 32, 64, 256)
  - tid-icon.icns  (macOS multi-size PNG-packed ICNS: 128, 256, 512)
"""
import struct
import zlib
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ICON_DIR = REPO_ROOT / "assets" / "icon"

# Pantone RGBA colours
CLOUD_DANCER = np.array([240, 239, 234, 255], dtype=np.float32)
BORDER_GRAY = np.array([196, 193, 184, 255], dtype=np.float32)
MOCHA_MOUSSE = np.array([164, 120, 100, 255], dtype=np.float32)
DEEP_CHARCOAL = np.array([28, 30, 32, 255], dtype=np.float32)
AQUA_SPLASH = np.array([135, 206, 210, 255], dtype=np.float32)
VIVA_MAGENTA = np.array([187, 38, 73, 255], dtype=np.float32)


def _sd_round_rect(px, py, cx, cy, half_w, half_h, radius):
    qx = np.abs(px - cx) - (half_w - radius)
    qy = np.abs(py - cy) - (half_h - radius)
    out_d = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    in_d = np.minimum(np.maximum(qx, qy), 0.0)
    return out_d + in_d - radius


def _sd_segment(px, py, ax, ay, bx, by):
    pax, pay = px - ax, py - ay
    bax, bay = bx - ax, by - ay
    denom = max(bax * bax + bay * bay, 1e-8)
    h = np.clip((pax * bax + pay * bay) / denom, 0.0, 1.0)
    return np.hypot(pax - bax * h, pay - bay * h)


def _blend(canvas, color, sdf, aa):
    alpha = np.clip(0.5 - sdf / aa, 0.0, 1.0)[..., None] * (color[3] / 255.0)
    canvas[..., :3] = canvas[..., :3] * (1.0 - alpha) + color[:3] * alpha
    canvas[..., 3:4] = np.maximum(canvas[..., 3:4], alpha * 255.0)


def render_icon_rgba(size: int) -> np.ndarray:
    """Render `(size, size, 4)` uint8 RGBA array in canonical 512x512 virtual coordinates."""
    y_idx, x_idx = np.mgrid[0:size, 0:size].astype(np.float32)
    scale = 512.0 / float(size)
    px = (x_idx + 0.5) * scale
    py = (y_idx + 0.5) * scale
    aa = max(scale * 1.15, 1.15)

    img = np.zeros((size, size, 4), dtype=np.float32)

    # 1. Outer squircle border + Cloud Dancer base
    _blend(img, BORDER_GRAY, _sd_round_rect(px, py, 256, 256, 240, 240, 108), aa)
    _blend(img, CLOUD_DANCER, _sd_round_rect(px, py, 256, 256, 231, 231, 101), aa)

    # 2. Mocha Mousse frame + Deep Charcoal instrument well
    _blend(img, MOCHA_MOUSSE, _sd_round_rect(px, py, 256, 256, 192, 192, 76), aa)
    _blend(img, DEEP_CHARCOAL, _sd_round_rect(px, py, 256, 256, 174, 174, 60), aa)

    # 3. Stylized 5-ray hand landmark constellation (Aqua Splash bones)
    segments = [
        (252, 384, 252, 302),
        (174, 282, 212, 248), (212, 248, 252, 240), (252, 240, 292, 248), (292, 248, 328, 268),
        (252, 302, 174, 282), (174, 282, 144, 244),
        (252, 302, 212, 248), (212, 248, 202, 158),
        (252, 302, 252, 240), (252, 240, 252, 138),
        (252, 302, 292, 248), (292, 248, 302, 160),
        (252, 302, 328, 268), (328, 268, 346, 198),
    ]
    d_bones = np.full((size, size), 1e6, dtype=np.float32)
    for ax, ay, bx, by in segments:
        d_bones = np.minimum(d_bones, _sd_segment(px, py, ax, ay, bx, by) - 7.5)
    _blend(img, AQUA_SPLASH, d_bones, aa)

    # 4. Landmark joints
    nodes = [
        (252, 384, 16.0, MOCHA_MOUSSE),
        (252, 302, 14.0, AQUA_SPLASH),
        (144, 244, 11.5, CLOUD_DANCER),
        (202, 158, 11.5, CLOUD_DANCER),
        (252, 138, 13.0, AQUA_SPLASH),
        (302, 160, 11.5, CLOUD_DANCER),
        (346, 198, 11.5, CLOUD_DANCER),
    ]
    for nx, ny, rad, col in nodes:
        d_node = np.hypot(px - nx, py - ny) - rad
        _blend(img, DEEP_CHARCOAL, d_node - 3.5, aa)
        _blend(img, col, d_node, aa)

    # 5. Top-right Viva Magenta REC tally dot with Cloud Dancer ring
    d_tally = np.hypot(px - 390, py - 122) - 24.0
    _blend(img, CLOUD_DANCER, d_tally - 6.0, aa)
    _blend(img, VIVA_MAGENTA, d_tally, aa)

    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def encode_png(rgba: np.ndarray) -> bytes:
    """Encode `(H, W, 4)` uint8 RGBA array into standard PNG bytes using stdlib `zlib`."""
    h, w, _ = rgba.shape

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)  # 8-bit RGBA
    # Prepend filter byte 0 (None) to each row
    raw_rows = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))
    idat = zlib.compress(raw_rows, level=9)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def encode_ico(png_by_size: dict[int, bytes]) -> bytes:
    """Pack PNG images (e.g. 32, 64, 256) into a Windows `.ico` container."""
    sizes = sorted(png_by_size)
    header = struct.pack("<HHH", 0, 1, len(sizes))
    offset = 6 + 16 * len(sizes)
    entries, payloads = [], []
    for sz in sizes:
        data = png_by_size[sz]
        dim_byte = 0 if sz >= 256 else sz
        entries.append(struct.pack("<BBBBHHII", dim_byte, dim_byte, 0, 0, 1, 32, len(data), offset))
        payloads.append(data)
        offset += len(data)
    return header + b"".join(entries) + b"".join(payloads)


def encode_icns(png_by_size: dict[int, bytes]) -> bytes:
    """Pack PNG images (128 -> ic07, 256 -> ic08, 512 -> ic09) into a macOS `.icns` container."""
    tag_map = {64: b"icp6", 128: b"ic07", 256: b"ic08", 512: b"ic09"}
    blocks = []
    for sz, tag in sorted(tag_map.items()):
        if sz in png_by_size:
            data = png_by_size[sz]
            blocks.append(tag + struct.pack(">I", 8 + len(data)) + data)
    body = b"".join(blocks)
    return b"icns" + struct.pack(">I", 8 + len(body)) + body


def build_all_icons(out_dir: Path = ICON_DIR) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sizes = (32, 64, 128, 256, 512)
    png_bytes = {}
    written = {}
    for sz in sizes:
        data = encode_png(render_icon_rgba(sz))
        png_bytes[sz] = data
        p = out_dir / f"tid-icon-{sz}.png"
        p.write_bytes(data)
        written[f"png_{sz}"] = p

    ico_path = out_dir / "tid-icon.ico"
    ico_path.write_bytes(encode_ico({k: png_bytes[k] for k in (32, 64, 256)}))
    written["ico"] = ico_path

    icns_path = out_dir / "tid-icon.icns"
    icns_path.write_bytes(encode_icns({k: png_bytes[k] for k in (64, 128, 256, 512)}))
    written["icns"] = icns_path
    return written


if __name__ == "__main__":
    files = build_all_icons()
    print("Generated TİD Studio icons:")
    for k, path in files.items():
        print(f"  {k:<8} -> {path.relative_to(REPO_ROOT)} ({path.stat().st_size:,} bytes)")
