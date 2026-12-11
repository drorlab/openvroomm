#!/bin/bash
# OpenMM 8.6.1 with patches/ applied (runtime kernels compiled to cubin, neighbour padding knob, ...), CUDA only.
set -euxo pipefail
export CUDACXX=$BUILD_PREFIX/bin/nvcc
cmake -S . -B build ${CMAKE_ARGS} -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_PREFIX_PATH="$PREFIX" \
  -DOPENMM_BUILD_CUDA_LIB=ON -DOPENMM_BUILD_OPENCL_LIB=OFF -DOPENMM_BUILD_HIP_LIB=OFF \
  -DOPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=OFF -DOPENMM_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF \
  -DOPENMM_GENERATE_API_DOCS=OFF -DOPENMM_BUILD_PYTHON_WRAPPERS=ON \
  -DCUDAToolkit_ROOT="$PREFIX/targets/x86_64-linux" -DPYTHON_EXECUTABLE="$PYTHON" -DSWIG_EXECUTABLE="$BUILD_PREFIX/bin/swig"
cmake --build build -j "${CPU_COUNT:-8}"
cmake --install build
cmake --build build --target PythonInstall -j "${CPU_COUNT:-8}"
