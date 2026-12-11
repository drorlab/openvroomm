# Building OpenVrooMM from source

These steps build one Python environment for the GPU architecture you choose. They compile OpenMM 8.6.1 with the
OpenVrooMM patches, then compile FastLMI and VroommNonbondedForce against it. A GPU is not needed to compile, but a
CUDA-capable machine is needed to run the final installation. These steps do not guarantee a glibc 2.17-compatible
build. For glibc 2.17 compatibility, use the [published pip wheel](README.md#install-with-pip).

The example uses Conda or Mamba for an isolated compiler/toolkit environment. It needs Linux x86-64, Git, a C++
compiler, CMake 3.24+, SWIG 4.3, Python development packages, and the CUDA 12.4 toolkit. The host must have an
NVIDIA driver compatible with CUDA 12.4; the driver is not installed by these commands. Choose `CUDA_ARCHS` for the
GPU you want to run on: for example,
`89-real` for an L4, `80-real` for an A100, or `61-real` for a P4. Use a semicolon-separated list to include several
GPU types.

```bash
conda create -n openvroomm-build -c conda-forge \
  python=3.12 numpy cython cmake make swig=4.3 doxygen \
  gcc_linux-64=13 gxx_linux-64=13 \
  cuda-nvcc=12.4 cuda-cudart-dev=12.4 cuda-nvrtc-dev=12.4 \
  libcufft-dev cuda-driver-dev=12.4 cuda-profiler-api=12.4 cuda-version=12.4
git clone https://github.com/drorlab/openvroomm.git
cd openvroomm
conda activate openvroomm-build

export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="$CXX"
export CUDACXX="$CONDA_PREFIX/bin/nvcc"
export CUDA_ARCHS="89-real"  # L4; change this for your GPU

# Fetch OpenMM 8.6.1 and apply the five OpenVrooMM patches.
git clone --depth 1 --branch 8.6.1 https://github.com/openmm/openmm.git openmm
for patch in "$PWD"/patches/*.patch; do
  git -C openmm -c user.name=openvroomm -c user.email=openvroomm@localhost am "$patch"
done

# Build and install patched OpenMM, including its Python bindings and CUDA platform.
cmake -S openmm -B build/openmm -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX" -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
  -DOPENMM_BUILD_CUDA_LIB=ON -DOPENMM_BUILD_OPENCL_LIB=OFF -DOPENMM_BUILD_HIP_LIB=OFF \
  -DOPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=OFF -DOPENMM_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF \
  -DOPENMM_GENERATE_API_DOCS=OFF -DOPENMM_BUILD_PYTHON_WRAPPERS=ON \
  -DCUDAToolkit_ROOT="$CONDA_PREFIX" -DPYTHON_EXECUTABLE="$CONDA_PREFIX/bin/python"
cmake --build build/openmm -j "$(nproc)"
cmake --install build/openmm
cmake --build build/openmm --target PythonInstall -j "$(nproc)"

# Build and install FastLMI and VroommNonbondedForce for the selected GPU architecture(s).
cmake -S fastlmi -B build/fastlmi -DCMAKE_BUILD_TYPE=Release \
  -DOPENMM_DIR="$CONDA_PREFIX" -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX" \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" -DCUDAToolkit_ROOT="$CONDA_PREFIX" \
  -DPython3_EXECUTABLE="$CONDA_PREFIX/bin/python"
cmake --build build/fastlmi -j "$(nproc)"
cmake --install build/fastlmi

cmake -S vroommnb -B build/vroommnb -DCMAKE_BUILD_TYPE=Release \
  -DOPENMM_DIR="$CONDA_PREFIX" -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX" \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" -DCUDAToolkit_ROOT="$CONDA_PREFIX" \
  -DPython3_EXECUTABLE="$CONDA_PREFIX/bin/python"
cmake --build build/vroommnb -j "$(nproc)"
cmake --install build/vroommnb

python -m openmm.testInstallation
python -c "import fastlmi, vroommnb; print('OpenVrooMM plugins imported successfully')"
```

If you use Python 3.11, create the build environment with `python=3.11`. To build for more than one GPU generation,
set `CUDA_ARCHS` to a quoted list, for example `"61-real;75-real;80-real;89-real;90-real;90-virtual"`. OpenMM's own CUDA
kernels compile for the detected GPU at runtime; this setting controls the architectures compiled into FastLMI and
VroommNonbondedForce.

## Build the pip wheels

`wheels/build_manylinux.sh` builds the PyPI-compliant `openvroomm` wheels (`manylinux2014_x86_64`, CPython 3.11
and 3.12) inside the PyPA image `quay.io/pypa/manylinux2014_x86_64`. It needs Linux x86-64, Docker and network
access, but no GPU, and takes about 10 minutes on 32 cores:

```bash
bash wheels/build_manylinux.sh wheelhouse        # PYTHONS=cp312-cp312 for one Python
```

Inside the container (`wheels/container_build.sh`) it installs the CUDA 12.4 toolkit from NVIDIA's RHEL 7
repository, then builds OpenMM 8.6.1 with `patches/`, FastLMI and VroommNonbondedForce (sm_61 to sm_90) with the
image's devtoolset GCC, which links newer C++ runtime parts statically. `wheels/make_wheel.py` packs one wheel per
Python, `auditwheel repair` tags it `manylinux2014_x86_64`, and `wheels/check_symbols.py` checks that every library
needs at most GLIBC 2.17 and GLIBCXX 3.4.19. The CUDA driver and the CUDA runtime, NVRTC and cuFFT stay outside
the wheel: they come from the driver and from the `nvidia-*-cu12` wheels that pip installs, so `auditwheel show`
reports `linux_x86_64` for them while the symbol policy is `manylinux_2_17`. The wheels and `SHA256SUMS` land in
`wheelhouse/`. On CentOS 7 and other glibc < 2.28 systems, install with `pip install --only-binary=:all:` so pip
picks numpy and scipy releases that still have manylinux2014 wheels.
