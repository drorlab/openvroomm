#!/bin/bash
# Build the patched OpenMM (8.6.1 + patches/) + FastLMI into one conda prefix.
#
#   OPENMM_SRC=...  FASTLMI_SRC=...  PREFIX=...  bash build.sh
#
# CUDA: uses $CUDA_HOME if set (e.g. after `module load cuda/12.8`), otherwise installs
# the CUDA 12.8 toolkit from conda-forge into the prefix.
# CUDA_ARCHS: native architectures for FastLMI's ahead-of-time kernels (default 86-real,
# RTX 3090 / A40). OpenMM's own kernels are compiled at runtime by NVRTC.
set -euo pipefail
: "${OPENMM_SRC:?path to the openmm checkout}"
: "${FASTLMI_SRC:?path to fastlmi}"
: "${PREFIX:?install prefix (conda env path)}"
CUDA_ARCHS=${CUDA_ARCHS:-86-real}
JOBS=${JOBS:-$(nproc)}
MAMBA=${MAMBA:-micromamba}

pkgs=(python=3.12 numpy cython "swig=4.3" "cmake>=3.24" make doxygen "gxx_linux-64=13" "gcc_linux-64=13" sysroot_linux-64=2.28)
if [ -z "${CUDA_HOME:-}" ]; then
  pkgs+=(cuda-nvcc=12.8 cuda-cudart-dev=12.8 cuda-nvrtc-dev=12.8 libcufft-dev cuda-driver-dev=12.8 cuda-profiler-api=12.8 cuda-version=12.8)
fi
if [ ! -x "$PREFIX/bin/python" ]; then
  $MAMBA create -y -p "$PREFIX" -c conda-forge "${pkgs[@]}"
fi
# No shell activation (works the same under conda, mamba or micromamba): put the prefix
# first on PATH and point CMake at its compilers explicitly.
export PATH="$PREFIX/bin:$PATH" CONDA_PREFIX="$PREFIX"
export CC="$PREFIX/bin/x86_64-conda-linux-gnu-gcc" CXX="$PREFIX/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="$CXX"
CUDA_ROOT=${CUDA_HOME:-$PREFIX}
# conda-forge's CUDA keeps headers/libs under targets/x86_64-linux
[ -d "$PREFIX/targets/x86_64-linux" ] && [ -z "${CUDA_HOME:-}" ] && export CUDAToolkit_ROOT=$PREFIX
export CUDACXX=$CUDA_ROOT/bin/nvcc
nvcc --version | tail -2

echo "=== OpenMM ==="
cmake -S "$OPENMM_SRC" -B "$PREFIX/build/openmm" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_PREFIX_PATH="$PREFIX" \
  -DOPENMM_BUILD_CUDA_LIB=ON -DOPENMM_BUILD_OPENCL_LIB=OFF -DOPENMM_BUILD_HIP_LIB=OFF \
  -DOPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=OFF -DOPENMM_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF \
  -DOPENMM_GENERATE_API_DOCS=OFF -DOPENMM_BUILD_PYTHON_WRAPPERS=ON \
  -DCUDAToolkit_ROOT="$CUDA_ROOT" -DPYTHON_EXECUTABLE="$PREFIX/bin/python"
cmake --build "$PREFIX/build/openmm" -j "$JOBS"
cmake --install "$PREFIX/build/openmm"
cmake --build "$PREFIX/build/openmm" --target PythonInstall -j "$JOBS"
python -c "import openmm; print('openmm', openmm.version.full_version, 'failures:', openmm.Platform.getPluginLoadFailures())"

echo "=== FastLMI ==="
cmake -S "$FASTLMI_SRC" -B "$PREFIX/build/fastlmi" -DCMAKE_BUILD_TYPE=Release \
  -DOPENMM_DIR="$PREFIX" -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" \
  -DCUDAToolkit_ROOT="$CUDA_ROOT" -DPython3_EXECUTABLE="$PREFIX/bin/python"
cmake --build "$PREFIX/build/fastlmi" -j "$JOBS"
cmake --install "$PREFIX/build/fastlmi"
python -c "import openmm, fastlmi; print('fastlmi ok', fastlmi.LangevinMiddleIntegrator(300, 1, 0.002))"
echo "=== build done ==="
