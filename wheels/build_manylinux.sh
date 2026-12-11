#!/bin/bash
# Build the openvroomm pip wheels (manylinux2014_x86_64, CPython 3.11 and 3.12) in the PyPA manylinux2014 image.
#
# usage: bash wheels/build_manylinux.sh [OUT_DIR]       (default ./wheelhouse)
#   Needs docker, network access and Linux x86-64; no GPU. Builds OpenMM 8.6.1 + patches/, FastLMI and
#   VroommNonbondedForce (sm_61..sm_90) with the image's devtoolset GCC and NVIDIA's CUDA 12.4 for RHEL 7, packs
#   the wheels (wheels/make_wheel.py), runs auditwheel repair, and checks the GLIBC/GLIBCXX symbol versions.
#   Takes ~10 min on 32 cores. Env: PYTHONS="cp312-cp312" for one Python, WORK_DIR=... to keep the build tree,
#   IMAGE=... for another image tag,
#   WHEEL_VERSION=1.2.0rc1 to override the version (e.g. for TestPyPI).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=$(realpath -m "${1:-./wheelhouse}")
IMAGE=${IMAGE:-quay.io/pypa/manylinux2014_x86_64}
mkdir -p "$OUT"
vols=(-v "$REPO:/src:ro" -v "$OUT:/out")
[ -n "${WORK_DIR:-}" ] && mkdir -p "$WORK_DIR" && vols+=(-v "$(realpath "$WORK_DIR"):/work")
docker pull "$IMAGE"
docker image inspect --format '{{index .RepoDigests 0}}' "$IMAGE" | tee "$OUT/image.txt"
docker run --rm "${vols[@]}" -e PYTHONS="${PYTHONS:-cp311-cp311 cp312-cp312}" -e JOBS="${JOBS:-$(nproc)}" -e WHEEL_VERSION="${WHEEL_VERSION:-}" \
  "$IMAGE" bash /src/wheels/container_build.sh 2>&1 | tee "$OUT/build.log"
ls -l "$OUT"/*.whl
