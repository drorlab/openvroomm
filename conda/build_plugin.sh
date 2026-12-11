#!/bin/bash
# FastLMI or VroommNonbondedForce against the openmm in $PREFIX.
set -euxo pipefail
export CUDACXX=$BUILD_PREFIX/bin/nvcc
cmake -S . -B build ${CMAKE_ARGS} -DCMAKE_BUILD_TYPE=Release -DOPENMM_DIR="$PREFIX" -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS:?set by recipe.yaml}" \
  -DCUDAToolkit_ROOT="$PREFIX/targets/x86_64-linux" -DPython3_EXECUTABLE="$PYTHON" -DSWIG_EXECUTABLE="$BUILD_PREFIX/bin/swig"
cmake --build build -j "${CPU_COUNT:-8}"
cmake --install build
