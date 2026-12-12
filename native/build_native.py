"""Build script for Tripwire native C++17 shared libraries (tripwire_slm, tripwire_proxy).

Strictly build-time only: invokes MSVC cl.exe (via vcvars64.bat) on Windows or g++ on Linux.
"""

from __future__ import annotations

import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
NATIVE_DIR = ROOT / "native"
INC_DIR = NATIVE_DIR / "include"
SRC_DIR = NATIVE_DIR / "src"
BIN_DIR = NATIVE_DIR / "bin"
BUILD_DIR = NATIVE_DIR / "build"

VCVARS_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    r"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
]


def _find_vcvars64() -> str:
    env_override = os.environ.get("TRIPWIRE_VCVARS64")
    if env_override and Path(env_override).exists():
        return env_override
    for cand in VCVARS_CANDIDATES:
        if Path(cand).exists():
            return cand
    raise FileNotFoundError(
        "Could not locate vcvars64.bat. Checked: " + ", ".join(VCVARS_CANDIDATES)
    )


def build_windows() -> None:
    vcvars = _find_vcvars64()
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    targets = [
        ("tripwire_slm", SRC_DIR / "tripwire_slm.cpp", BIN_DIR / "tripwire_slm.dll"),
        ("tripwire_proxy", SRC_DIR / "tripwire_proxy.cpp", BIN_DIR / "tripwire_proxy.dll"),
    ]

    for name, src, out_dll in targets:
        obj_path = BUILD_DIR / f"{name}.obj"
        imp_lib = BUILD_DIR / f"{name}.lib"
        cmd_str = (
            f'call "{vcvars}" >nul && '
            f'cl /nologo /O2 /EHsc /arch:AVX2 /std:c++17 /W4 /WX '
            f'/D_CRT_SECURE_NO_WARNINGS /I"{INC_DIR}" /LD "{src}" '
            f'/Fo"{obj_path}" /Fe"{out_dll}" /link /IMPLIB:"{imp_lib}"'
        )
        print(f"[build_native] Compiling {name} -> {out_dll}")
        proc = subprocess.run(
            cmd_str,
            shell=True,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        if proc.stdout.strip():
            print(proc.stdout.strip())
        if proc.stderr.strip():
            print(proc.stderr.strip(), file=sys.stderr)
        if proc.returncode != 0:
            raise RuntimeError(f"Compilation failed for {name} (exit {proc.returncode})")
        if not out_dll.exists():
            raise RuntimeError(f"Expected output missing: {out_dll}")


def build_linux() -> None:
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    cxx = os.environ.get("CXX", "g++")
    if not shutil.which(cxx):
        raise FileNotFoundError(f"C++ compiler not found: {cxx}")

    targets = [
        ("tripwire_slm", SRC_DIR / "tripwire_slm.cpp", BIN_DIR / "libtripwire_slm.so"),
        ("tripwire_proxy", SRC_DIR / "tripwire_proxy.cpp", BIN_DIR / "libtripwire_proxy.so"),
    ]

    arch_flags = ["-mavx2", "-mfma"] if platform.machine().lower() in ("x86_64", "amd64") else []
    for name, src, out_so in targets:
        cmd = [
            cxx,
            "-O2",
            *arch_flags,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            f"-I{INC_DIR}",
            str(src),
            "-pthread",
            "-o",
            str(out_so),
        ]
        print(f"[build_native] Compiling {name} -> {out_so}")
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        if proc.stdout.strip():
            print(proc.stdout.strip())
        if proc.stderr.strip():
            print(proc.stderr.strip(), file=sys.stderr)
        if proc.returncode != 0:
            raise RuntimeError(f"Compilation failed for {name} (exit {proc.returncode})")


def main() -> int:
    system = platform.system().lower()
    if system == "windows":
        build_windows()
    else:
        build_linux()
    print("[build_native] Build complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
