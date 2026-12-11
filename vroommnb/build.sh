#!/bin/bash
# Build VroommNonbondedForce against an OpenMM prefix (e.g. one made by fastlmi/build.sh).  PREFIX=/opt/env bash build.sh
set -euo pipefail
: "${PREFIX:?OpenMM prefix}"
CUDA_ARCHS=${CUDA_ARCHS:-86-real}
export PATH="$PREFIX/bin:$PATH" CONDA_PREFIX="$PREFIX"
export CC="$PREFIX/bin/x86_64-conda-linux-gnu-gcc" CXX="$PREFIX/bin/x86_64-conda-linux-gnu-g++" CUDAHOSTCXX="$PREFIX/bin/x86_64-conda-linux-gnu-g++"
SRC=$(cd "$(dirname "$0")" && pwd)
cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release -DOPENMM_DIR="$PREFIX" -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" -DCMAKE_CUDA_FLAGS="${EXTRA_CUDA_FLAGS:-}" -DCUDAToolkit_ROOT="$PREFIX" -DPython3_EXECUTABLE="$PREFIX/bin/python"
cmake --build "$SRC/build" -j "$(nproc)"
cmake --install "$SRC/build"
python -c "import openmm, vroommnb; print('vroommnb ok', vroommnb.VroommNonbondedForce(1.2, 1.0, 2.19))"
