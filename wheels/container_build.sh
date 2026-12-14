#!/bin/bash
# Runs inside quay.io/pypa/manylinux2014_x86_64 (started by wheels/build_manylinux.sh): builds patched OpenMM 8.6.1,
# FastLMI and VroommNonbondedForce for each CPython, packs one wheel per Python (wheels/make_wheel.py) and repairs it
# with auditwheel to manylinux2014_x86_64.
#   /src  the repository (read-only)      /out  wheels + logs      /work  build tree (optional volume)
# Env: PYTHONS (default "cp311-cp311 cp312-cp312"), JOBS (default nproc), CUDA_ARCHS.
set -euxo pipefail
PYTHONS=${PYTHONS:-"cp311-cp311 cp312-cp312"}
JOBS=${JOBS:-$(nproc)}
CUDA_ARCHS=${CUDA_ARCHS:-"61-real;70-real;75-real;80-real;86-real;89-real;90-real;90-virtual"}
OPENMM_TAG=8.6.1
W=/work; mkdir -p $W /out
gcc --version | head -1

# CUDA 12.4 toolkit (compiler, headers, link stubs) from NVIDIA's RHEL 7 repository: the last CUDA for RHEL/CentOS 7
if [ ! -x /usr/local/cuda-12.4/bin/nvcc ]; then
  yum-config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/rhel7/x86_64/cuda-rhel7.repo
  yum install -y -q cuda-nvcc-12-4 cuda-cudart-devel-12-4 cuda-nvrtc-devel-12-4 libcufft-devel-12-4 \
    cuda-driver-devel-12-4 cuda-profiler-api-12-4
fi
CUDA=/usr/local/cuda-12.4
export PATH=$CUDA/bin:$PATH CUDACXX=$CUDA/bin/nvcc CUDAHOSTCXX=$(command -v g++)
nvcc --version | tail -2
# doxygen (OpenMM's Python wrapper generator parses its XML; CentOS 7's 1.8.5 is too old): conda-forge, glibc 2.17
if [ ! -x $W/tools/bin/doxygen ]; then
  curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C $W bin/micromamba
  MAMBA_ROOT_PREFIX=$W/mamba $W/bin/micromamba create -y -q -p $W/tools -c conda-forge doxygen
fi
DOXYGEN=$W/tools/bin/doxygen; $DOXYGEN --version

# OpenMM 8.6.1 + patches
# The marker (written only after every patch applied) records the base tag and its commit and a digest of patches/*.patch;
# a checkout whose marker differs, is missing, or is mid-am is deleted and cloned again.
PATCH_DIGEST=$(cat /src/patches/*.patch | sha256sum | cut -d' ' -f1)
MARKER=$W/openmm.build-marker
reuse=0
if [ -d $W/openmm/.git ] && [ -f $MARKER ] && [ ! -d $W/openmm/.git/rebase-apply ]; then
  base=$(git -C $W/openmm rev-parse "$OPENMM_TAG^{commit}" 2>/dev/null || echo none)
  [ "$(cat $MARKER)" = "tag=$OPENMM_TAG base=$base patches=$PATCH_DIGEST" ] && reuse=1
fi
if [ $reuse = 0 ]; then
  rm -rf $W/openmm $MARKER
  git clone -q --depth 1 --branch $OPENMM_TAG https://github.com/openmm/openmm.git $W/openmm
  base=$(git -C $W/openmm rev-parse "$OPENMM_TAG^{commit}")
  git -C $W/openmm -c user.name=openvroomm -c user.email=openvroomm@localhost am /src/patches/*.patch
  echo "tag=$OPENMM_TAG base=$base patches=$PATCH_DIGEST" > $MARKER
  rm -rf $W/build-* $W/prefix-*   # built from the old sources
fi

for PY in $PYTHONS; do
  V=$W/venv-$PY; P=$W/prefix-$PY; B=$W/build-$PY
  [ -x $V/bin/python ] || /opt/python/$PY/bin/python -m venv $V
  $V/bin/pip install -q --only-binary=numpy 'numpy>=2,<3' cython setuptools wheel 'swig==4.3.*' 'cmake>=3.24,<4'
  export PATH=$V/bin:$CUDA/bin:$PATH
  cmake -S $W/openmm -B $B/openmm -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$P \
    -DOPENMM_BUILD_CUDA_LIB=ON -DOPENMM_BUILD_OPENCL_LIB=OFF -DOPENMM_BUILD_HIP_LIB=OFF \
    -DOPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=OFF -DOPENMM_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF \
    -DOPENMM_GENERATE_API_DOCS=OFF -DOPENMM_BUILD_PYTHON_WRAPPERS=ON \
    -DCUDAToolkit_ROOT=$CUDA -DPYTHON_EXECUTABLE=$V/bin/python -DSWIG_EXECUTABLE=$V/bin/swig -DDOXYGEN_EXECUTABLE=$DOXYGEN
  cmake --build $B/openmm -j $JOBS
  cmake --install $B/openmm
  cmake --build $B/openmm --target PythonInstall -j $JOBS
  for plugin in fastlmi vroommnb; do
    cmake -S /src/$plugin -B $B/$plugin -DCMAKE_BUILD_TYPE=Release -DOPENMM_DIR=$P -DCMAKE_INSTALL_PREFIX=$P \
      -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" -DCUDAToolkit_ROOT=$CUDA -DPython3_EXECUTABLE=$V/bin/python \
      -DSWIG_EXECUTABLE=$V/bin/swig -DCMAKE_CUDA_FLAGS="--threads 0"   # nvcc compiles the architectures in parallel
    cmake --build $B/$plugin -j $JOBS
    cmake --install $B/$plugin
  done
  rm -rf $W/raw-$PY && mkdir -p $W/raw-$PY
  $V/bin/python /src/wheels/make_wheel.py --prefix $P --site "$($V/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["platlib"])')" \
    --openmm-src $W/openmm --repo /src --out $W/raw-$PY
done

# auditwheel: the CUDA driver and the nvidia-* pip libraries stay external (found through RPATH at run time).
# `auditwheel show` (no --exclude) then prints linux_x86_64 because of them; its symbol policy line is the check.
# only the wheels of this build's Pythons (not raw-* directories left by earlier runs with other PYTHONS)
rm -rf $W/repaired && mkdir -p $W/repaired
for PY in $PYTHONS; do
  for whl in $W/raw-$PY/*.whl; do
    auditwheel repair --plat manylinux2014_x86_64 -w $W/repaired \
      --exclude libcuda.so.1 --exclude libcudart.so.12 --exclude libnvrtc.so.12 --exclude 'libnvrtc-builtins.so.12*' \
      --exclude libcufft.so.11 "$whl"
  done
done
WHEELS=$(cd $W/repaired && ls *.whl)
for whl in $WHEELS; do rm -f /out/$whl; cp $W/repaired/$whl /out/$whl; done
for whl in $WHEELS; do auditwheel show "/out/$whl"; done 2>&1 | tee /out/auditwheel_show.txt
(cd /out && /opt/python/cp312-cp312/bin/python /src/wheels/check_symbols.py $WHEELS) 2>&1 | tee /out/symbols.txt
(cd /out && sha256sum $WHEELS > SHA256SUMS)   # checksums only: no ls output in the file
(cd /out && ls -l $WHEELS)
cat /out/SHA256SUMS
