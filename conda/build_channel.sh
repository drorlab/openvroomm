#!/bin/bash
# Build the openvroomm conda channel (openmm 8.6.1 vroomm build, fastlmi, vroommnb; Python 3.11 and 3.12) from source.
#
# usage: bash conda/build_channel.sh [WORK_DIR]      (default ./work)
#   Makes WORK_DIR with the layout rattler-build expects:
#     WORK_DIR/recipe.yaml, variants.yaml, build_*.sh     (copied from conda/)
#     WORK_DIR/src/openmm                                 (OpenMM 8.6.1 from GitHub, patches/*.patch applied)
#     WORK_DIR/src/fastlmi, WORK_DIR/src/vroommnb         (copied from this repository)
#   then builds the packages into WORK_DIR/channel (OUT_DIR=... to put them elsewhere). Install them with
#     CHANNEL_DIR=WORK_DIR/channel bash conda/install.sh ENV_PREFIX
#
# Needs git, curl and Linux x86-64; no GPU (the CUDA toolchain comes from conda-forge). The build compiles OpenMM once
# per Python version and both plugins for 7 GPU architectures, so use a machine with many cores and tens of GB free
# in WORK_DIR and rattler-build's package cache.
# RATTLER_BUILD=/path/to/rattler-build to use an existing binary; otherwise v0.80.2 is downloaded into WORK_DIR/bin.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(realpath -m "${1:-./work}")
OUT=$(realpath -m "${OUT_DIR:-$WORK/channel}")
OPENMM_TAG=8.6.1
RATTLER_VERSION=v0.80.2

mkdir -p "$WORK/src" "$WORK/bin" "$OUT"
cd "$WORK"

# OpenMM 8.6.1 + patches (git am needs a committer identity; a throwaway one is set for this checkout only)
if [ ! -d src/openmm/.git ]; then
  git clone --depth 1 --branch "$OPENMM_TAG" https://github.com/openmm/openmm.git src/openmm
  git -C src/openmm -c user.name=openvroomm -c user.email=openvroomm@localhost am "$REPO"/patches/*.patch
else
  echo "using the existing src/openmm ($(git -C src/openmm log -1 --format='%h %s'))"
fi

# the plugins and the recipe
rm -rf src/fastlmi src/vroommnb
cp -r "$REPO/fastlmi" "$REPO/vroommnb" src/
rm -rf src/fastlmi/build src/vroommnb/build
cp "$REPO"/conda/*.sh "$REPO"/conda/*.yaml .

# rattler-build
RB=${RATTLER_BUILD:-$(command -v rattler-build || true)}
if [ -z "$RB" ]; then
  RB=$WORK/bin/rattler-build
  if [ ! -x "$RB" ]; then
    curl -fsSL -o "$RB" \
      "https://github.com/prefix-dev/rattler-build/releases/download/$RATTLER_VERSION/rattler-build-x86_64-unknown-linux-musl"
    chmod +x "$RB"
  fi
fi
"$RB" --version

"$RB" build --recipe recipe.yaml -m variants.yaml -c conda-forge --output-dir "$OUT"

# an empty noarch subdir, so the channel works as -c file://... (install.sh also adds it)
mkdir -p "$OUT/noarch"
[ -f "$OUT/noarch/repodata.json" ] || echo '{"info":{"subdir":"noarch"},"packages":{},"packages.conda":{}}' > "$OUT/noarch/repodata.json"
ls -la "$OUT/linux-64/"
echo "channel: $OUT   install with: CHANNEL_DIR=$OUT bash $REPO/conda/install.sh ENV_PREFIX"
