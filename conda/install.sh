#!/bin/bash
# Install openvroomm (openmm + fastlmi + vroommnb) from its conda channel and check them on every local GPU.
# For CentOS 7+ / glibc >= 2.17 and a driver that supports CUDA 12.4 (R550+); GPUs sm_61 (Titan Xp, P40/P4),
# sm_70-90 (V100, T4, A100, RTX 3090, A40, L4, RTX 4090, H100).
#
# usage: bash install.sh [ENV_PREFIX]          (default ~/envs/vroomm)
#   or, with nothing downloaded first:
#   curl -fsSL https://github.com/drorlab/openvroomm/releases/download/v1.2/install.sh | bash -s -- ~/envs/vroomm
#   The conda channel is taken from $CHANNEL_DIR, else from channel/ next to this script, else from ./channel, else
#   the prebuilt release bundle is downloaded from GitHub (OPENVROOMM_TAG, default v1.2) into ~/.cache/openvroomm
#   and checked against its published SHA-256. Build your own channel with conda/build_channel.sh.
#   SKIP_CHECK=1 to install only. WITH_OPENFE=1 also installs OpenFE 1.12 into the env (for vroommnb.openfe; OpenFE's
#   metadata asks for openmm < 8.5, so its dependencies are installed normally and openfe itself with --no-deps).
# Installs ENV_PREFIX/bin/vroomm-check (check_install.py on every GPU) and ENV_PREFIX/bin/vroomm-tune (tune.py).
# Then:  ENV_PREFIX/bin/python your_script.py   (or micromamba activate ENV_PREFIX)
set -euo pipefail
BUILD=9; OPENMM_PIN="openmm=8.6.1=*vroomm*_$BUILD"   # the package versions conda/recipe.yaml builds
PKGS=("$OPENMM_PIN" "fastlmi=0.3.0=*_$BUILD" "vroommnb=0.8.2=*_$BUILD")
PREFIX=$(realpath -m "${1:-$HOME/envs/vroomm}")
TAG=${OPENVROOMM_TAG:-v1.2}; BUNDLE=openvroomm-8.6.1-vroomm1.2
REPO_URL=https://github.com/drorlab/openvroomm/releases/download/$TAG
# piped from curl, $0 is the shell: there is no script directory
if [ -f "$0" ]; then HERE=$(cd "$(dirname "$0")" && pwd); else HERE=$PWD; fi
if [ -n "${CHANNEL_DIR:-}" ]; then CH=$CHANNEL_DIR
elif [ -f "$HERE/channel/linux-64/repodata.json" ]; then CH=$HERE/channel
elif [ -f "$PWD/channel/linux-64/repodata.json" ]; then CH=$PWD/channel
else   # the prebuilt bundle from the GitHub release
  CACHE=${XDG_CACHE_HOME:-$HOME/.cache}/openvroomm/$TAG
  if [ ! -f "$CACHE/$BUNDLE/channel/linux-64/repodata.json" ]; then
    mkdir -p "$CACHE"
    echo "downloading $BUNDLE.tar ($TAG, ~230 MB) to $CACHE"
    curl -fL --retry 3 -o "$CACHE/$BUNDLE.tar" "$REPO_URL/$BUNDLE.tar"
    curl -fsSL -o "$CACHE/$BUNDLE.tar.sha256" "$REPO_URL/$BUNDLE.tar.sha256"
    (cd "$CACHE" && sha256sum -c "$BUNDLE.tar.sha256") || { echo "checksum mismatch for $BUNDLE.tar" >&2; exit 1; }
    tar xf "$CACHE/$BUNDLE.tar" -C "$CACHE" && rm -f "$CACHE/$BUNDLE.tar"
  fi
  HERE=$CACHE/$BUNDLE; CH=$HERE/channel
fi
if [ ! -f "$CH/linux-64/repodata.json" ]; then
  echo "no conda channel at $CH (expected $CH/linux-64/repodata.json)." >&2
  echo "Build one with: bash conda/build_channel.sh WORK_DIR, then rerun with CHANNEL_DIR=WORK_DIR/channel" >&2
  exit 1
fi
CH=$(realpath "$CH")
mkdir -p "$CH/noarch"; [ -f "$CH/noarch/repodata.json" ] || \
  echo '{"info":{"subdir":"noarch"},"packages":{},"packages.conda":{}}' > "$CH/noarch/repodata.json"
MM=$(command -v micromamba || true)
if [ -z "$MM" ]; then   # a private micromamba, no shell init
  mkdir -p "$HOME/.local/mm" && curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o "$HOME/.local/mm/mm.tar.bz2" || exit 1
  # bzip2 is missing on some minimal images; python3's tarfile reads .tar.bz2 without it
  if command -v bzip2 > /dev/null; then tar -xjf "$HOME/.local/mm/mm.tar.bz2" -C "$HOME/.local/mm" bin/micromamba
  else python3 -c "import sys, tarfile; tarfile.open(sys.argv[1]).extract('bin/micromamba', sys.argv[2])" "$HOME/.local/mm/mm.tar.bz2" "$HOME/.local/mm"; fi
  rm -f "$HOME/.local/mm/mm.tar.bz2"
  MM=$HOME/.local/mm/bin/micromamba
fi
export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-$HOME/.local/mm/root}
# cuda-version=12.4 keeps the CUDA runtime (cudart, nvrtc, cufft) at what an R550 driver runs natively
"$MM" create -y -p "$PREFIX" --override-channels -c "file://$CH" -c conda-forge \
  python=3.12 "${PKGS[@]}" cuda-version=12.4
if [ "${WITH_OPENFE:-0}" = 1 ]; then
  "$MM" install -y -p "$PREFIX" --override-channels -c "file://$CH" -c conda-forge "$OPENMM_PIN" cuda-version=12.4 \
    cinnabar click "gufe=1.12.0" kartograf konnektor lomap2 matplotlib-base networkx openfe-analysis "openff-toolkit-base=0.18.1" \
    openff-units "openmmforcefields=0.16.0" "openmmtools=0.27.1" packaging pint plugcli pooch psutil pydantic pygraphviz \
    "pymbar=4.2.0" pytest rdkit rich threadpoolctl typing-extensions ambertools   # openfecli imports pytest at startup
  "$MM" install -y -p "$PREFIX" --no-deps -c conda-forge "openfe-base=1.12.0=*_1" "openfe=1.12.0=*_1"
  "$PREFIX/bin/python" -c "import openmm, openfe, vroommnb.openfe; print('openfe', openfe.__version__, 'on openmm', openmm.__version__)"
fi
"$MM" list -p "$PREFIX" | grep -E "^ *(openmm|fastlmi|vroommnb|cuda-version|cuda-cudart|cuda-nvrtc|libcufft) "
# the check and tune scripts as commands in the env (next to this script, or from the repo layout)
mkdir -p "$PREFIX/share/openvroomm"
for f in check_install.py tune.py; do
  for d in "$HERE" "$HERE/../vroommnb"; do [ -f "$d/$f" ] && { cp "$d/$f" "$PREFIX/share/openvroomm/"; break; }; done
done
cat > "$PREFIX/bin/vroomm-check" <<EOS
#!/bin/bash
# check_install.py on every visible GPU (or: vroomm-check --device N)
export OPENMM_CACHE_DIR=\${OPENMM_CACHE_DIR:-\$HOME/.cache/openvroomm}
if [ \$# -gt 0 ]; then exec "$PREFIX/bin/python" "$PREFIX/share/openvroomm/check_install.py" "\$@"; fi
# CUDA device ordinals as this process sees them (CUDA_VISIBLE_DEVICES renumbers from 0)
if [ -n "\${CUDA_VISIBLE_DEVICES+x}" ]; then n=\$(echo "\$CUDA_VISIBLE_DEVICES" | tr ',' '\\n' | grep -c .)
else n=\$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | grep -c .); fi
[ "\$n" -gt 0 ] || { echo "vroomm-check: no CUDA GPU found (nvidia-smi failed or none visible)" >&2; exit 1; }
rc=0
for dev in \$(seq 0 \$((n - 1))); do
  echo "=== GPU \$dev"; "$PREFIX/bin/python" "$PREFIX/share/openvroomm/check_install.py" --device "\$dev" || rc=1
done
exit \$rc
EOS
cat > "$PREFIX/bin/vroomm-tune" <<EOS
#!/bin/bash
# tune.py: fastest VroommNonbondedForce settings for one system on this GPU (CUDA_VISIBLE_DEVICES picks the GPU)
export OPENMM_CACHE_DIR=\${OPENMM_CACHE_DIR:-\$HOME/.cache/openvroomm}
exec "$PREFIX/bin/python" "$PREFIX/share/openvroomm/tune.py" "\$@"
EOS
chmod +x "$PREFIX/bin/vroomm-check" "$PREFIX/bin/vroomm-tune"
echo "installed: $PREFIX (commands: $PREFIX/bin/vroomm-check, $PREFIX/bin/vroomm-tune)"
[ "${SKIP_CHECK:-0}" = 1 ] && exit 0
exec "$PREFIX/bin/vroomm-check"
