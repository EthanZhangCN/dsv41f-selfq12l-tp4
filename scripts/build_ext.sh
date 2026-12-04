#!/usr/bin/env bash
# Build exllamav3_ext.so for the current torch + CUDA + arch, output to ext/.
#
# The exllamav3 source is bundled in plugin/exllamav3/. This script compiles
# the exllamav3_ext extension in an isolated Docker container matching the
# production runtime image (ghcr.io/canoziia/vllm-sm80:latest) so the .so is
# ABI-compatible with the serve container's torch 2.14 + cu130.
#
# Output: ext/exllamav3_ext.so
#
# Requirements:
#   - Docker with nvidia-container-toolkit
#   - A GPU visible at build time (TORCH_CUDA_ARCH_LIST controls which sm_XX to
#     compile for; default 8.0 for CMP170HX / A100)
#   - ~10 GB free disk for the build tree
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

IMAGE=${IMAGE:-ghcr.io/canoziia/vllm-sm80:latest}
ARCH=${TORCH_CUDA_ARCH_LIST:-8.0}
BUILD_DIR=${BUILD_DIR:-$REPO_ROOT/build/exllamav3}
OUT=$REPO_ROOT/ext/exllamav3_ext.so

mkdir -p "$BUILD_DIR" "$REPO_ROOT/ext"

if [ -f "$OUT" ]; then
  echo "ext already exists: $OUT"
  echo "  remove it to rebuild, or set FORCE=1"
  [ "${FORCE:-0}" = 1 ] || exit 0
  rm -f "$OUT"
fi

echo "Building exllamav3_ext.so for sm_$ARCH inside $IMAGE ..."
echo "  build dir: $BUILD_DIR (deleted on success)"

# Run the build inside the serve image so the .so links against the exact
# torch/cuBLAS/cuSPARSE version that will load it at serve time.
docker run --rm --runtime=nvidia \
  -e NVIDIA_VISIBLE_DEVICES=${BUILD_GPU:-0} \
  -e TORCH_CUDA_ARCH_LIST="$ARCH" \
  -e MAX_JOBS=${MAX_JOBS:-$(nproc)} \
  --user 0:0 \
  -v "$REPO_ROOT/plugin/exllamav3:/src:ro" \
  -v "$BUILD_DIR:/build" \
  --entrypoint bash "$IMAGE" -c '
    set -euo pipefail
    cp -r /src /build/src
    cd /build/src
    # Build the extension; setup.py reads TORCH_CUDA_ARCH_LIST
    python3 setup.py build_ext --inplace 2>&1 | tail -50
    # Find the produced .so and copy it to a known location
    SO=$(find . -name "exllamav3_ext*.so" -not -path "*/build/*" | head -1)
    if [ -z "$SO" ]; then
      SO=$(find . -name "exllamav3_ext*.so" | head -1)
    fi
    [ -n "$SO" ] || { echo "no .so produced"; exit 1; }
    cp "$SO" /build/exllamav3_ext.so
    echo "BUILD OK: /build/exllamav3_ext.so"
  '

if [ ! -f "$BUILD_DIR/exllamav3_ext.so" ]; then
  echo "build failed: $BUILD_DIR/exllamav3_ext.so not produced"
  exit 1
fi

mv "$BUILD_DIR/exllamav3_ext.so" "$OUT"
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"

# Cleanup build tree unless KEEP_BUILD=1
if [ "${KEEP_BUILD:-0}" != 1 ]; then
  rm -rf "$BUILD_DIR"
fi

echo "Done. You can now bash scripts/start.sh"
