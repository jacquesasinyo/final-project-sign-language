"""Build and install clickable TİD Studio launchers for Linux, macOS, and Windows.

Clicking the installed app icon starts the Python localhost server (`http://127.0.0.1:8420`)
in the background (preferring `.venv` when present) and opens it in a regular browser tab.
If the server is already running on port 8420, clicking the icon simply opens a new tab.

Usage:
    python3 scripts/install_launcher.py                     # generate bundles + install for current OS
    python3 scripts/install_launcher.py --desktop           # also place clickable icon on ~/Desktop
    python3 scripts/install_launcher.py --bundle-only       # generate Linux/macOS/Windows bundles under launchers/
    python3 scripts/install_launcher.py --uninstall         # remove installed user-level launcher & icons
"""
import argparse
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from build_icons import build_all_icons  # noqa: E402


def _make_executable(path: Path):
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def generate_linux_bundle(repo_root: Path, icon_files: dict[str, Path], port: int = 8420) -> dict[str, Path]:
    out_dir = repo_root / "launchers" / "linux"
    out_dir.mkdir(parents=True, exist_ok=True)
    launch_sh = out_dir / "tid-studio-launch.sh"

    script = f"""#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="{repo_root}"
PORT="{port}"
URL="http://127.0.0.1:${{PORT}}"
LOG_DIR="${{REPO_ROOT}}/outputs"
mkdir -p "${{LOG_DIR}}"

if [[ -x "${{REPO_ROOT}}/.venv/bin/python" ]]; then
  PY_BIN="${{REPO_ROOT}}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY_BIN="$(command -v python3)"
else
  PY_BIN="$(command -v python)"
fi

# If server is already alive, open a fresh browser tab immediately
if "${{PY_BIN}}" -B -c "import sys, urllib.request; urllib.request.urlopen('${{URL}}/api/health', timeout=0.6)" >/dev/null 2>&1; then
  if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "${{URL}}" >/dev/null 2>&1 &
  else
    "${{PY_BIN}}" -B -m webbrowser "${{URL}}" >/dev/null 2>&1 &
  fi
  exit 0
fi

cd "${{REPO_ROOT}}"
export PYTHONPATH="${{REPO_ROOT}}/src${{PYTHONPATH:+:${{PYTHONPATH}}}}"
nohup "${{PY_BIN}}" -B -m tsl.server --port "${{PORT}}" >>"${{LOG_DIR}}/studio_server.log" 2>&1 &
"""
    launch_sh.write_text(script, encoding="utf-8")
    _make_executable(launch_sh)

    icon_png = icon_files["png_256"]
    desktop_file = out_dir / "tid-recognizer.desktop"
    desktop_content = f"""[Desktop Entry]
Version=1.0
Type=Application
Name=TİD Studio
GenericName=Turkish Sign Language Recognizer
Comment=Real-Time Isolated Turkish Sign Language Recognition & Diagnostics Studio
Exec="{launch_sh}"
Path={repo_root}
Icon={icon_png}
Terminal=false
Categories=Science;Education;AudioVideo;
Keywords=TID;Sign;Language;AUTSL;MediaPipe;
StartupNotify=true
"""
    desktop_file.write_text(desktop_content, encoding="utf-8")
    _make_executable(desktop_file)
    return {"launch_sh": launch_sh, "desktop_file": desktop_file}


def generate_macos_bundle(repo_root: Path, icon_files: dict[str, Path], port: int = 8420) -> Path:
    app_dir = repo_root / "launchers" / "macos" / "TID Studio.app"
    macos_dir = app_dir / "Contents" / "MacOS"
    res_dir = app_dir / "Contents" / "Resources"
    macos_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(icon_files["icns"], res_dir / "tid-icon.icns")

    plist = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDisplayName</key>
  <string>TİD Studio</string>
  <key>CFBundleName</key>
  <string>TID Studio</string>
  <key>CFBundleIdentifier</key>
  <string>tr.edu.marmara.ee4297.tidstudio</string>
  <key>CFBundleVersion</key>
  <string>0.2.0</string>
  <key>CFBundleShortVersionString</key>
  <string>0.2.0</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleExecutable</key>
  <string>tid-studio</string>
  <key>CFBundleIconFile</key>
  <string>tid-icon.icns</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
"""
    (app_dir / "Contents" / "Info.plist").write_text(plist, encoding="utf-8")

    exec_path = macos_dir / "tid-studio"
    exec_script = f"""#!/bin/zsh
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
REPO_ROOT="{repo_root}"
PORT="{port}"
URL="http://127.0.0.1:${{PORT}}"
LOG_DIR="${{REPO_ROOT}}/outputs"
mkdir -p "${{LOG_DIR}}"

if [[ -x "${{REPO_ROOT}}/.venv/bin/python" ]]; then
  PY_BIN="${{REPO_ROOT}}/.venv/bin/python"
else
  PY_BIN="$(command -v python3)"
fi

if "${{PY_BIN}}" -B -c "import urllib.request; urllib.request.urlopen('${{URL}}/api/health', timeout=0.6)" >/dev/null 2>&1; then
  open "${{URL}}"
  exit 0
fi

cd "${{REPO_ROOT}}"
export PYTHONPATH="${{REPO_ROOT}}/src${{PYTHONPATH:+:${{PYTHONPATH}}}}"
nohup "${{PY_BIN}}" -B -m tsl.server --port "${{PORT}}" >>"${{LOG_DIR}}/studio_server.log" 2>&1 &
exit 0
"""
    exec_path.write_text(exec_script, encoding="utf-8")
    _make_executable(exec_path)
    return app_dir


def generate_windows_bundle(repo_root: Path, icon_files: dict[str, Path], port: int = 8420) -> dict[str, Path]:
    out_dir = repo_root / "launchers" / "windows"
    out_dir.mkdir(parents=True, exist_ok=True)
    vbs_path = out_dir / "TID_Studio.vbs"
    bat_path = out_dir / "TID_Studio.bat"

    # Windowless VBScript launcher (no black cmd.exe window flash)
    vbs_script = f"""Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
repoRoot = "{repo_root}"
If Not fso.FolderExists(repoRoot) Then
  repoRoot = fso.GetParentFolderName(fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName)))
End If
shell.CurrentDirectory = repoRoot
Set env = shell.Environment("PROCESS")
env("PYTHONPATH") = repoRoot & "\\src"
env("PYTHONDONTWRITEBYTECODE") = "1"

venvPyw = repoRoot & "\\.venv\\Scripts\\pythonw.exe"
venvPy = repoRoot & "\\.venv\\Scripts\\python.exe"
If fso.FileExists(venvPyw) Then
  pyCmd = Chr(34) & venvPyw & Chr(34)
ElseIf fso.FileExists(venvPy) Then
  pyCmd = Chr(34) & venvPy & Chr(34)
Else
  pyCmd = "pythonw.exe"
End If

shell.Run pyCmd & " -m tsl.server --port {port}", 0, False
"""
    vbs_path.write_text(vbs_script, encoding="utf-8")

    bat_script = f"""@echo off
cd /d "%~dp0..\\.."
set PYTHONPATH=%CD%\\src
if exist ".venv\\Scripts\\python.exe" (
  start "" ".venv\\Scripts\\pythonw.exe" -B -m tsl.server --port {port}
) else (
  start "" python -B -m tsl.server --port {port}
)
"""
    bat_path.write_text(bat_script, encoding="utf-8")
    return {"vbs": vbs_path, "bat": bat_path, "ico": icon_files["ico"]}


def install_linux(linux_bundle: dict[str, Path], icon_files: dict[str, Path], svg_icon: Path, add_desktop: bool):
    home = Path.home()
    apps_dir = home / ".local" / "share" / "applications"
    icons_base = home / ".local" / "share" / "icons" / "hicolor"
    apps_dir.mkdir(parents=True, exist_ok=True)

    for sz in (32, 64, 128, 256, 512):
        dest = icons_base / f"{sz}x{sz}" / "apps"
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(icon_files[f"png_{sz}"], dest / "tid-recognizer.png")

    scalable = icons_base / "scalable" / "apps"
    scalable.mkdir(parents=True, exist_ok=True)
    if svg_icon.exists():
        shutil.copy2(svg_icon, scalable / "tid-recognizer.svg")

    installed_icon = icons_base / "256x256" / "apps" / "tid-recognizer.png"
    desktop_text = linux_bundle["desktop_file"].read_text(encoding="utf-8")
    desktop_text = desktop_text.replace(f"Icon={icon_files['png_256']}", f"Icon={installed_icon}")

    target_desktop = apps_dir / "tid-recognizer.desktop"
    target_desktop.write_text(desktop_text, encoding="utf-8")
    _make_executable(target_desktop)

    installed = [target_desktop]
    if add_desktop and (home / "Desktop").is_dir():
        desk_shortcut = home / "Desktop" / "tid-recognizer.desktop"
        desk_shortcut.write_text(desktop_text, encoding="utf-8")
        _make_executable(desk_shortcut)
        # Mark trusted on GNOME/Gio if gio is available
        if shutil.which("gio"):
            subprocess.run(["gio", "set", str(desk_shortcut), "metadata::trusted", "true"], check=False)
        installed.append(desk_shortcut)

    if shutil.which("update-desktop-database"):
        subprocess.run(["update-desktop-database", str(apps_dir)], check=False)
    return installed


def install_macos(app_bundle: Path, add_desktop: bool):
    user_apps = Path.home() / "Applications"
    user_apps.mkdir(parents=True, exist_ok=True)
    dst = user_apps / "TID Studio.app"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(app_bundle, dst)
    installed = [dst]
    if add_desktop and (Path.home() / "Desktop").is_dir():
        desk_app = Path.home() / "Desktop" / "TID Studio.app"
        if desk_app.exists():
            shutil.rmtree(desk_app)
        shutil.copytree(app_bundle, desk_app)
        installed.append(desk_app)
    return installed


def install_windows(win_bundle: dict[str, Path], repo_root: Path, add_desktop: bool):
    appdata = os.environ.get("APPDATA", "")
    start_menu = Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
    targets = [start_menu / "TID Studio.lnk"]
    if add_desktop and (Path.home() / "Desktop").is_dir():
        targets.append(Path.home() / "Desktop" / "TID Studio.lnk")

    created = []
    for lnk in targets:
        lnk.parent.mkdir(parents=True, exist_ok=True)
        ps = (
            f'$s=(New-Object -COM WScript.Shell).CreateShortcut("{lnk}");'
            f'$s.TargetPath="wscript.exe";'
            f'$s.Arguments="\\"{win_bundle["vbs"]}\\"";'
            f'$s.WorkingDirectory="{repo_root}";'
            f'$s.IconLocation="{win_bundle["ico"]},0";'
            f'$s.Description="TID Recognizer Localhost Studio";'
            f"$s.Save()"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
        created.append(lnk)
    return created


def uninstall_current_os():
    home = Path.home()
    removed = []
    candidates = [
        home / ".local" / "share" / "applications" / "tid-recognizer.desktop",
        home / "Desktop" / "tid-recognizer.desktop",
        home / ".local" / "share" / "icons" / "hicolor" / "scalable" / "apps" / "tid-recognizer.svg",
        home / "Applications" / "TID Studio.app",
        home / "Desktop" / "TID Studio.app",
    ]
    for sz in (32, 64, 128, 256, 512):
        candidates.append(home / ".local" / "share" / "icons" / "hicolor" / f"{sz}x{sz}" / "apps" / "tid-recognizer.png")

    for p in candidates:
        if p.is_dir():
            shutil.rmtree(p)
            removed.append(p)
        elif p.exists():
            p.unlink()
            removed.append(p)
    return removed


def build_all_launchers(repo_root: Path = REPO_ROOT, port: int = 8420):
    icon_dir = repo_root / "assets" / "icon"
    icon_files = build_all_icons(icon_dir)
    linux = generate_linux_bundle(repo_root, icon_files, port=port)
    macos = generate_macos_bundle(repo_root, icon_files, port=port)
    windows = generate_windows_bundle(repo_root, icon_files, port=port)
    return {"icons": icon_files, "linux": linux, "macos": macos, "windows": windows}


def main():
    ap = argparse.ArgumentParser(description="Build & install clickable TİD Studio desktop launchers")
    ap.add_argument("--port", type=int, default=8420)
    ap.add_argument("--bundle-only", action="store_true", help="Only build launchers/ & assets/icon/ without installing to user OS dirs")
    ap.add_argument("--desktop", action="store_true", help="Also place a clickable launcher on ~/Desktop")
    ap.add_argument("--uninstall", action="store_true", help="Remove user-installed launcher & icons")
    args = ap.parse_args()

    if args.uninstall:
        removed = uninstall_current_os()
        print("Removed launcher files:" if removed else "Nothing to remove.")
        for p in removed:
            print(f"  - {p}")
        return

    bundles = build_all_launchers(REPO_ROOT, port=args.port)
    print("Built cross-platform icon & launcher bundles:")
    print(f"  Linux   -> {bundles['linux']['desktop_file'].relative_to(REPO_ROOT)}")
    print(f"  macOS   -> {bundles['macos'].relative_to(REPO_ROOT)}")
    print(f"  Windows -> {bundles['windows']['vbs'].relative_to(REPO_ROOT)}")

    if args.bundle_only:
        return

    svg_icon = REPO_ROOT / "assets" / "icon" / "tid-icon.svg"
    if sys.platform.startswith("linux"):
        installed = install_linux(bundles["linux"], bundles["icons"], svg_icon, add_desktop=args.desktop)
    elif sys.platform == "darwin":
        installed = install_macos(bundles["macos"], add_desktop=args.desktop)
    elif sys.platform == "win32":
        installed = install_windows(bundles["windows"], REPO_ROOT, add_desktop=args.desktop)
    else:
        print(f"OS {sys.platform!r} not auto-installed; use bundles under launchers/")
        return

    print("\nInstalled clickable app icon for your OS:")
    for p in installed:
        print(f"  ✓ {p}")


if __name__ == "__main__":
    main()
