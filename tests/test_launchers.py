import struct
from pathlib import Path


def test_icons_and_cross_platform_launchers(tmp_path: Path):
    import sys
    from tsl.server import REPO_ROOT

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from install_launcher import build_all_launchers

    bundles = build_all_launchers(repo_root=tmp_path, port=8420)
    icons = bundles["icons"]

    # 1. Verify PNG magic signature + IHDR dimensions
    png256 = icons["png_256"].read_bytes()
    assert png256[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", png256[16:24])
    assert (w, h) == (256, 256)

    # 2. Verify Windows ICO header (0, type=1, count=3)
    ico = icons["ico"].read_bytes()
    reserved, ico_type, count = struct.unpack("<HHH", ico[:6])
    assert (reserved, ico_type, count) == (0, 1, 3)

    # 3. Verify macOS ICNS magic ('icns' + total byte length)
    icns = icons["icns"].read_bytes()
    assert icns[:4] == b"icns"
    assert struct.unpack(">I", icns[4:8])[0] == len(icns)

    # 4. Verify Linux, macOS, and Windows clickable bundles
    desktop_txt = bundles["linux"]["desktop_file"].read_text(encoding="utf-8")
    assert "Name=TİD Studio" in desktop_txt and "Terminal=false" in desktop_txt
    assert (bundles["macos"] / "Contents" / "Info.plist").is_file()
    assert (bundles["macos"] / "Contents" / "Resources" / "tid-icon.icns").is_file()
    assert (bundles["macos"] / "Contents" / "MacOS" / "tid-studio").is_file()
    assert bundles["windows"]["vbs"].is_file() and bundles["windows"]["bat"].is_file()
