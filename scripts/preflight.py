#!/usr/bin/env python3
"""Preflight checks for a machine that will run the project.

This script does not launch Minecraft. It verifies the Python environment,
Java, CMake, the display/port situation and the Git checkout so installation
problems appear before a long training run.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_PACKAGES = (
    "craftground",
    "gymnasium",
    "numpy",
    "psutil",
    "stable-baselines3",
    "tensorboard",
    "torch",
)


def _status(ok: bool, label: str, detail: str = "") -> bool:
    prefix = "OK  " if ok else "FAIL"
    line = f"[{prefix}] {label}"
    if detail:
        line += f": {detail}"
    print(line)
    return ok


def _warn(label: str, detail: str = "") -> None:
    line = f"[WARN] {label}"
    if detail:
        line += f": {detail}"
    print(line)


def check_python() -> bool:
    version = platform.python_version()
    ok = sys.version_info >= (3, 11)
    _status(ok, "Python >= 3.11", version)
    if ok and sys.version_info[:2] != (3, 11):
        _warn(
            "El proyecto fue probado con Python 3.11",
            f"actual: {version}. CraftGround puede requerir exactamente 3.11.",
        )
    return ok


def check_packages() -> bool:
    ok = True
    for package in REQUIRED_PACKAGES:
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            _status(False, f"Paquete {package}", "no instalado")
            ok = False
        else:
            _status(True, f"Paquete {package}", version)
    return ok


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command, capture_output=True, text=True, check=False
    )


def _find_executable(name: str) -> str | None:
    executable = name + (".exe" if os.name == "nt" else "")
    candidates = [
        Path(sys.executable).with_name(executable),
        Path(sys.prefix) / "bin" / executable,
        Path(sys.prefix) / "Library" / "bin" / executable,
        Path(sys.prefix) / "Scripts" / executable,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return shutil.which(name)


def check_java() -> bool:
    java = _find_executable("java")
    javac = _find_executable("javac")
    if java is None:
        _status(False, "java en PATH", "no encontrado")
        return False
    if javac is None:
        _status(False, "javac en PATH", "no encontrado; instala un JDK, no solo un JRE")
        return False

    java_result = _run([java, "-version"])
    java_text = java_result.stdout + java_result.stderr
    java_match = re.search(r'version "?(\d+)', java_text)
    if java_result.returncode != 0 or java_match is None:
        _status(False, "java -version", java_text.strip() or "sin salida")
        return False
    java_major = int(java_match.group(1))
    _status(True, "java", f"major {java_major}")

    javac_result = _run([javac, "-version"])
    javac_text = (javac_result.stdout + javac_result.stderr).strip()
    javac_match = re.search(r"javac\s+(\d+)", javac_text)
    if javac_result.returncode != 0 or javac_match is None:
        _status(False, "javac -version", javac_text or "sin salida")
        return False
    javac_major = int(javac_match.group(1))
    _status(True, "javac", f"major {javac_major}")

    if java_major != 21 or javac_major != 21:
        _status(
            False,
            "JDK 21",
            f"java={java_major}, javac={javac_major}; CraftGround MC 1.21 requiere 21",
        )
        return False
    return True


def check_cmake() -> bool:
    cmake = _find_executable("cmake")
    if cmake is None:
        _status(False, "cmake en PATH", "no encontrado")
        return False
    result = _run([cmake, "--version"])
    text = result.stdout + result.stderr
    match = re.search(r"cmake version\s+(\d+)\.(\d+)", text)
    if result.returncode != 0 or match is None:
        _status(False, "cmake --version", text.strip() or "sin salida")
        return False
    version = (int(match.group(1)), int(match.group(2)))
    required = (4, 2) if os.name == "nt" else (3, 28)
    ok = version >= required
    _status(
        ok,
        "CMake",
        f"{version[0]}.{version[1]} (requerido >= {required[0]}.{required[1]})",
    )
    return ok


def check_display() -> None:
    if platform.system() != "Linux":
        return
    if os.environ.get("DISPLAY"):
        _status(True, "DISPLAY", os.environ["DISPLAY"])
    else:
        _warn(
            "DISPLAY no definido",
            "para CraftGround con ventana usa DISPLAY o xvfb-run -a",
        )


def check_port(port: int) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as error:
            _warn(
                f"Puerto {port} no disponible",
                f"{error}. Comprueba que no haya otro Minecraft/CraftGround.",
            )
        else:
            _status(True, f"Puerto {port}", "libre")


def check_git() -> None:
    git = shutil.which("git")
    if git is None:
        _warn("git no encontrado", "no se puede verificar el commit")
        return
    commit = _run([git, "rev-parse", "HEAD"])
    if commit.returncode != 0:
        _warn("No es un repositorio Git", str(PROJECT_ROOT))
        return
    _status(True, "Commit", commit.stdout.strip())
    status = _run([git, "status", "--porcelain"])
    if status.stdout.strip():
        _warn(
            "Working tree sucio",
            "hay cambios sin commitear; para experimentos conviene un checkout limpio",
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preflight del proyecto RL.")
    parser.add_argument("--port", type=int, default=8023)
    args = parser.parse_args(argv)

    print(f"Proyecto: {PROJECT_ROOT}")
    print(f"Plataforma: {platform.platform()}")
    print(f"Python: {sys.executable}")
    print()

    checks = [
        check_python(),
        check_packages(),
        check_java(),
        check_cmake(),
    ]
    check_display()
    check_port(args.port)
    check_git()

    print()
    if all(checks):
        print("Preflight OK: el entorno tiene lo necesario para intentar un smoke test.")
        return 0
    print("Preflight con fallos: corrige los FAIL antes de lanzar entrenamientos.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
