#!/usr/bin/env python3
"""Build OpenVrooMM wheels from the Linux x86-64 release channel.

Usage: python build_wheels.py CHANNEL_DIR OUTPUT_DIR
Requires zstd-capable tar, patchelf, and the wheel Python package.
The wheels use a Linux platform tag and the host C++ runtime (GCC 12 ABI).
Install them in fresh environments because they own the openmm namespace.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

PACKAGES = {"openmm": "8.6.1", "fastlmi": "0.3.0", "vroommnb": "0.8.2"}
PYTHON_MINORS = ("3.11", "3.12")
BUILD = "9"
VERSION = f"{PACKAGES['openmm']}+vroomm.{BUILD}"
CUDA_DEPS = {
    "cuda_runtime": ("nvidia-cuda-runtime-cu12", "12.4.127"),
    "cuda_nvrtc": ("nvidia-cuda-nvrtc-cu12", "12.4.127"),
    "cufft": ("nvidia-cufft-cu12", "11.2.1.3"),
}


def unpack(package, version, minor, channel, destination):
    abi = minor.replace(".", "")
    matches = list(channel.glob(f"{package}-{version}-*py{abi}_cuda124_*_{BUILD}.conda"))
    if len(matches) != 1:
        raise SystemExit(f"Expected one {package} build for CPython {minor}, found {len(matches)}")
    destination.mkdir()
    with ZipFile(matches[0]) as archive:
        for prefix in ("info-", "pkg-"):
            member, = (name for name in archive.namelist() if name.startswith(prefix))
            with archive.open(member) as source:
                compressed = destination / member
                with compressed.open("wb") as target:
                    shutil.copyfileobj(source, target)
                subprocess.run(["tar", "--zstd", "-xf", compressed, "-C", destination], check=True)
                compressed.unlink()

    index = json.loads((destination / "info/index.json").read_text())
    if (index["subdir"], index["name"], index["version"], index["build_number"]) != (
        "linux-64", package, version, int(BUILD)
    ):
        raise SystemExit(f"Unexpected package metadata in {matches[0]}")


def stage_package(package, minor, source, stage, metadata):
    site_packages = source / "lib" / f"python{minor}" / "site-packages"
    shutil.copytree(site_packages / package, stage / package, ignore=shutil.ignore_patterns("__pycache__"))
    libs = stage / "openmm" / "_vroomm_libs"
    plugins = libs / "plugins"
    plugins.mkdir(parents=True, exist_ok=True)
    for location, target in ((source / "lib", libs), (source / "lib/plugins", plugins)):
        for library in location.glob("*.so*"):
            shutil.copy2(library, target / library.name)
    shutil.copytree(source / "info/licenses", metadata / "licenses" / package)


def write_metadata(metadata, minor, tag):
    requirements = ["numpy>=1.23,<3", "scipy"]
    requirements.extend(f"{name}=={version}" for name, version in CUDA_DEPS.values())
    headers = [
        "Metadata-Version: 2.4",
        "Name: OpenMM",
        f"Version: {VERSION}",
        "Summary: OpenMM patched for OpenVrooMM, with FastLMI and VroommNonbondedForce",
        f"Requires-Python: =={minor}.*",
        "Project-URL: Source, https://github.com/ddrichman/openvroomm",
    ]
    headers.extend(
        f"License-File: {path.relative_to(metadata / 'licenses').as_posix()}"
        for path in sorted((metadata / "licenses").rglob("*")) if path.is_file()
    )
    headers.extend(f"Requires-Dist: {req}" for req in requirements)
    (metadata / "METADATA").write_text("\n".join(headers) + "\n\n")
    (metadata / "WHEEL").write_text(
        f"Wheel-Version: 1.0\nGenerator: openvroomm\nRoot-Is-Purelib: false\nTag: {tag}\n"
    )


def build(minor, channel, output):
    abi = f"cp{minor.replace('.', '')}"
    tag = f"{abi}-{abi}-linux_x86_64"
    with TemporaryDirectory(prefix=f"vroomm-{abi}-") as temporary:
        temp = Path(temporary)
        stage = temp / "wheel"
        metadata = stage / f"openmm-{VERSION}.dist-info"
        for package, version in PACKAGES.items():
            source = temp / package
            unpack(package, version, minor, channel, source)
            stage_package(package, minor, source, stage, metadata)
            if package == "vroommnb":
                pth = source / "lib" / f"python{minor}" / "site-packages" / "vroommnb-openfe.pth"
                shutil.copy2(pth, stage)

        version_file = stage / "openmm/version.py"
        lines = version_file.read_text().splitlines()
        lines = [
            "openmm_library_path = str(Path(__file__).resolve().parent / '_vroomm_libs')"
            if line.startswith("openmm_library_path =") else line
            for line in lines
        ]
        version_file.write_text("from pathlib import Path\n" + "\n".join(lines) + "\n")

        libs = stage / "openmm/_vroomm_libs"
        library_paths = [libs, libs / "plugins"]
        library_paths.extend(stage / "nvidia" / package / "lib" for package in CUDA_DEPS)
        for binary in sorted(stage.rglob("*.so")):
            paths = [f"$ORIGIN/{os.path.relpath(path, binary.parent)}" for path in library_paths]
            subprocess.run(["patchelf", "--force-rpath", "--set-rpath", ":".join(paths), binary], check=True)
        write_metadata(metadata, minor, tag)
        subprocess.run([sys.executable, "-m", "wheel", "pack", stage, "-d", output], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("channel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    channel = args.channel / "linux-64"
    args.output.mkdir(parents=True, exist_ok=True)
    for minor in PYTHON_MINORS:
        build(minor, channel, args.output)


if __name__ == "__main__":
    main()
