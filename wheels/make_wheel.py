#!/usr/bin/env python3
"""Pack one openvroomm wheel from a build made by wheels/container_build.sh.

usage: python make_wheel.py --prefix PREFIX --site SITE_PACKAGES --openmm-src OPENMM_SRC --repo REPO --out DIR

PREFIX holds lib/ and lib/plugins/ (OpenMM + FastLMI + VroommNB), SITE_PACKAGES the openmm, fastlmi and vroommnb Python
packages, OPENMM_SRC the patched OpenMM checkout (for its licenses). Same layout as conda/build_wheels.py: the
libraries go to openmm/_vroomm_libs (plugins/ under it) with an RPATH covering those and the nvidia-* wheels' lib
directories. Run with the Python the wheel is for; the result has a linux_x86_64 tag until auditwheel repair.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory

NAME = "openvroomm"
VERSION = os.environ.get("WHEEL_VERSION") or "1.2.0"   # WHEEL_VERSION: e.g. a release candidate for TestPyPI
CUDA_DEPS = {
    "cuda_runtime": ("nvidia-cuda-runtime-cu12", "12.4.127"),
    "cuda_nvrtc": ("nvidia-cuda-nvrtc-cu12", "12.4.127"),
    "cufft": ("nvidia-cufft-cu12", "11.2.1.3"),
}
SCRIPTS = {"vroomm-check": "vroommnb.check_install:main", "vroomm-tune": "vroommnb.tune:main"}


def licenses(openmm_src, repo):
    lic = openmm_src / "docs-source/licenses"
    return {
        "LICENSE": repo / "LICENSE",
        "NOTICE": repo / "NOTICE",
        "openmm/Licenses.txt": lic / "Licenses.txt",
        "openmm/LGPL.txt": lic / "LGPL.txt",
        "openmm/GPL.txt": lic / "GPL.txt",
        "fastlmi/LICENSE": repo / "fastlmi/LICENSE",
        "fastlmi/NOTICE": repo / "fastlmi/NOTICE",
        "fastlmi/NOTICE.cuPotential": repo / "fastlmi/NOTICE.cuPotential",
        "vroommnb/LICENSE": repo / "vroommnb/LICENSE",
        "vroommnb/LICENSE.pocketfft.md": repo / "vroommnb/platforms/reference/src/third_party/LICENSE.pocketfft.md",
    }


def write_metadata(dist_info, repo, tag, minor):
    requirements = ["numpy>=1.23,<3", "scipy"]
    requirements += [f"{name}=={version}" for name, version in CUDA_DEPS.values()]
    headers = [
        "Metadata-Version: 2.4",
        f"Name: {NAME}",
        f"Version: {VERSION}",
        "Summary: OpenMM 8.6.1 with the OpenVrooMM patches, FastLMI and VroommNonbondedForce (2-3x faster MD on NVIDIA GPUs)",
        "Author: Daniel D. Richman",
        "License-Expression: MIT AND LGPL-3.0-or-later AND Apache-2.0 AND BSD-3-Clause",
        *(f"License-File: {name}" for name in licenses(Path(), Path())),
        "Requires-Python: >=3.11,<3.13",   # one range per release (PyPI keeps the first file's); cpXY tags pick the wheel
        *(f"Requires-Dist: {req}" for req in requirements),
        "Project-URL: Source, https://github.com/drorlab/openvroomm",
        "Classifier: Programming Language :: Python :: 3",
        f"Classifier: Programming Language :: Python :: {minor}",
        "Classifier: Operating System :: POSIX :: Linux",
        "Classifier: Environment :: GPU :: NVIDIA CUDA :: 12",
        "Classifier: Topic :: Scientific/Engineering :: Chemistry",
        "Description-Content-Type: text/markdown",
    ]
    readme = (repo / "wheels/PYPI_README.md").read_text()
    (dist_info / "METADATA").write_text("\n".join(headers) + "\n\n" + readme)
    (dist_info / "WHEEL").write_text(
        f"Wheel-Version: 1.0\nGenerator: openvroomm make_wheel.py\nRoot-Is-Purelib: false\nTag: {tag}\n")
    (dist_info / "entry_points.txt").write_text(
        "[console_scripts]\n" + "".join(f"{k} = {v}\n" for k, v in SCRIPTS.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arg in ("prefix", "site", "openmm-src", "repo", "out"):
        ap.add_argument(f"--{arg}", type=Path, required=True)
    a = ap.parse_args()
    minor = f"{sys.version_info.major}.{sys.version_info.minor}"
    abi = f"cp{sys.version_info.major}{sys.version_info.minor}"
    tag = f"{abi}-{abi}-{sysconfig.get_platform().replace('-', '_')}"
    with TemporaryDirectory(prefix=f"openvroomm-{abi}-") as tmp:
        stage = Path(tmp) / "wheel"
        stage.mkdir()
        for package in ("openmm", "fastlmi", "vroommnb"):
            shutil.copytree(a.site / package, stage / package, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(a.site / "vroommnb-openfe.pth", stage)
        # console scripts' modules
        shutil.copy2(a.repo / "conda/check_install.py", stage / "vroommnb/check_install.py")
        shutil.copy2(a.repo / "vroommnb/tune.py", stage / "vroommnb/tune.py")

        libs = stage / "openmm/_vroomm_libs"
        (libs / "plugins").mkdir(parents=True)
        for location, target in ((a.prefix / "lib", libs), (a.prefix / "lib/plugins", libs / "plugins")):
            for library in location.glob("*.so*"):
                shutil.copy2(library, target / library.name, follow_symlinks=True)

        version_file = stage / "openmm/version.py"
        lines = [
            "openmm_library_path = str(Path(__file__).resolve().parent / '_vroomm_libs')"
            if line.startswith("openmm_library_path =") else line
            for line in version_file.read_text().splitlines()
        ]
        version_file.write_text("from pathlib import Path\n" + "\n".join(lines) + "\n")

        library_paths = [libs, libs / "plugins"] + [stage / "nvidia" / p / "lib" for p in CUDA_DEPS]
        for binary in sorted(stage.rglob("*.so")):
            rpath = ":".join(f"$ORIGIN/{os.path.relpath(p, binary.parent)}" for p in library_paths)
            subprocess.run(["patchelf", "--force-rpath", "--set-rpath", rpath, binary], check=True)

        dist_info = stage / f"{NAME}-{VERSION}.dist-info"
        (dist_info / "licenses").mkdir(parents=True)
        for name, source in licenses(a.openmm_src, a.repo).items():
            (dist_info / "licenses" / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dist_info / "licenses" / name)
        write_metadata(dist_info, a.repo, tag, minor)
        a.out.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "wheel", "pack", stage, "-d", a.out], check=True)


if __name__ == "__main__":
    main()
