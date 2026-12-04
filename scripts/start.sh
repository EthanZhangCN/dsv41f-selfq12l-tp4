#!/usr/bin/env bash
# DeepSeek-V4.1-Flash SELFQ12L — production start script.
#
# Brings the vllm-sm80 engine (vllm@b1af96f: FULL_DECODE_ONLY cudagraph, dspark
# N=5 spec decode, Lamport P2P all-reduce, fused kernels) to the EXL3 hybrid
# weights (layers 16-27 routed experts at ~2.9bpw, layers 28-31 native MXFP4,
# everything else native FP8/FP4). Frees ~10-12 GB/card so co-resident workers
# (e.g. a miner) stay resident.
#
# Path resolution: this script is self-contained inside the repo. All artifacts
# (plugin source, dist-info, exllamav3_ext.so, patched weight_utils.py) live
# under the repo root; only the model weights live outside (MODELS_DIR).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

IMAGE=${IMAGE:-ghcr.io/canoziia/vllm-sm80:latest}
NAME=${NAME:-dsv41-selfq12l-tp4}
GPUS=${GPUS:-0,1,2,3}
PORT=${PORT:-9009}

# Weights location: SELFQ12L model directory, see scripts/assemble_selfq12l.py
MODELS_DIR=${MODELS_DIR:-/models}
MODEL_NAME=${MODEL_NAME:-DeepSeek-V4.1-Flash-1017-SELFQ12L}
MODEL=/models/$MODEL_NAME

# Repo-internal artifacts (self-contained, no absolute host paths).
PLUGDIR=$REPO_ROOT/plugin/vllm-exl3/src/vllm_exl3
EXL3_PY=$REPO_ROOT/plugin/exllamav3/exllamav3
PLUGDISTINFO=$REPO_ROOT/ext/vllm_exl3-0.5.0.dist-info
EXT_SO=$REPO_ROOT/ext/exllamav3_ext.so
WEIGHT_UTILS=$REPO_ROOT/patches/vllm/model_executor/model_loader/weight_utils.py
CACHE_DIR=$REPO_ROOT/cache
mkdir -p "$CACHE_DIR/tmp" "$CACHE_DIR/triton" "$CACHE_DIR/tilelang"

SKIP_RE='^layers\.(1[6-9]|2[0-7])\.ffn\.experts\.\d+\.w[123]\.(weight|scale)'

MAX_MODEL_LEN=${MAX_MODEL_LEN:-1048576}
MAX_SEQS=${MAX_SEQS:-32}
MAX_BATCHED=${MAX_BATCHED:-3072}
ADAPTIVE=${ADAPTIVE:-true}
ADAPTIVE_DECAY=${ADAPTIVE_DECAY:-0.95}
KV_GB=${KV_GB:-2.2}
GPU_UTIL=${GPU_UTIL:-0.95}
OPT_PROFILE=${OPT_PROFILE:-auto}

[ -d "$MODELS_DIR/$MODEL_NAME" ] || {
  echo "missing model: $MODELS_DIR/$MODEL_NAME"
  echo "  -> run scripts/assemble_selfq12l.py first (or point MODELS_DIR at it)"
  exit 1
}
[ -f "$EXT_SO" ] || {
  echo "missing ext: $EXT_SO"
  echo "  -> run scripts/build_ext.sh first to compile exllamav3_ext.so for your arch"
  exit 1
}
[ -d "$PLUGDIR" ] || { echo "missing plugin: $PLUGDIR"; exit 1; }

if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then docker stop -t 120 "$NAME" > /dev/null; fi
if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then docker rm "$NAME" > /dev/null; fi

IFS=, read -r -a _g <<< "$GPUS"
KV_BYTES=$(python3 -c "print(int(float('$KV_GB') * 1e9))")
SPEC_JSON=$(python3 -c "import json;print(json.dumps({'method':'dspark','num_speculative_tokens':5,'use_local_argmax_reduction':True,'enable_adaptive_verification':'$ADAPTIVE'=='true','adaptive_verification_decay':float('$ADAPTIVE_DECAY')},separators=(',',':')))")
ENGRAM_JSON=${ENGRAM_CONFIG:-$(python3 -c "import json;print(json.dumps({'cpu_offload':True},separators=(',',':')))")}

NUMA_ARGS=()
if [ "${NUMA_BIND:-1}" = 1 ]; then
  _bus=0000:$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "${_g[0]}" | tr 'A-F' 'a-f' | grep -oE '[0-9a-f]{2}:[0-9a-f]{2}\.[0-9]$')
  _node=$(cat "/sys/bus/pci/devices/$_bus/numa_node")
  NUMA_ARGS=(--cpuset-cpus="$(tr -d ' ' < "/sys/devices/system/node/node$_node/cpulist")")
fi

CMD=(docker run -d --name "$NAME" --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES="$GPUS" --ipc=host --network host --user 0:0
  "${NUMA_ARGS[@]}"
  --cap-add SYS_NICE --ulimit memlock=-1 --ulimit stack=67108864
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e NVIDIA_DRIVER_CAPABILITIES=compute,utility -e HF_HUB_OFFLINE=1
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
  -e NCCL_IB_DISABLE=1
  -e VLLM_DSV4_MXFP4_DECODE_MAX_TOKENS=192
  -e VLLM_DSV41_OPT_PROFILE="$OPT_PROFILE"
  -e PYTHONUNBUFFERED=1
  -e TMPDIR=/root/.cache/tmp
  -e VLLM_PLUGINS=vllm_exl3
  -e VLLM_EXL3_MODEL_DIR="$MODEL"
  -e VLLM_EXL3_FAT_THRESHOLD=2048
  -e VLLM_EXL3_MOE_TP_ALIGN=128
  -e VLLM_EXL3_MOE_TP_ROTATE="${VLLM_EXL3_MOE_TP_ROTATE:-1}"
  -e VLLM_EXL3_COOP="${VLLM_EXL3_COOP:-1}"
  -e DSV41_SKIP_WEIGHT_RE="$SKIP_RE"
  -e TORCH_CUDA_ARCH_LIST="8.0"
  -e NCCL_CUMEM_ENABLE=0
  -e GLOO_SOCKET_IFNAME=lo
  -v "$MODELS_DIR:/models:ro"
  -v "$CACHE_DIR:/root/.cache"
  -v "$CACHE_DIR/triton:/root/.triton" -v "$CACHE_DIR/tilelang:/root/.tilelang"
  -v "$PLUGDIR:/usr/local/lib/python3.12/dist-packages/vllm_exl3:ro"
  -v "$PLUGDISTINFO:/usr/local/lib/python3.12/dist-packages/vllm_exl3-0.5.0.dist-info:ro"
  -v "$EXT_SO:/usr/local/lib/python3.12/dist-packages/exllamav3_ext.so:ro"
  -v "$EXL3_PY:/usr/local/lib/python3.12/dist-packages/exllamav3:ro"
  -v "$WEIGHT_UTILS:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/model_loader/weight_utils.py:ro"
  ${PRE_ARGS:+$PRE_ARGS}
  --entrypoint vllm "$IMAGE" serve "$MODEL"
  --host=0.0.0.0 --port="$PORT"
  --served-model-name=DeepSeek-V4.1-Flash
  --trust-remote-code --disable-custom-all-reduce --dtype=bfloat16
  --quantization exl3 --load-format safetensors --safetensors-load-strategy lazy
  --tensor-parallel-size=4 --decode-context-parallel-size=1 --pipeline-parallel-size=1
  --max-model-len="$MAX_MODEL_LEN" --max-num-seqs="$MAX_SEQS" --max-num-batched-tokens="$MAX_BATCHED"
  --gpu-memory-utilization="$GPU_UTIL"
  --kv-cache-dtype=auto --kv-cache-memory="$KV_BYTES"
  --prefix-cache-retention-interval=1024
  '--compilation-config={"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":192}'
  --enable-prefix-caching --enable-prompt-tokens-details
  --engram-config="$ENGRAM_JSON"
  --speculative-config="$SPEC_JSON"
  --per-request-spec-decode-metrics=detailed
  --tokenizer-mode=deepseek_v41 --enable-auto-tool-choice
  '--structured-outputs-config={"backend":"auto","disable_any_whitespace":false}'
  --tool-call-parser=deepseek_v41 --reasoning-parser=deepseek_v41
  --sse-keep-alive-interval=15)
if [ -n "${EXTRA_ARGS:-}" ]; then
  read -r -a _extra <<< "$EXTRA_ARGS"
  CMD+=("${_extra[@]}")
fi
if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
"${CMD[@]}" > /dev/null
echo "started $NAME on port $PORT (gpus=$GPUS util=$GPU_UTIL EXL3 hybrid + tp4pure engine)"
echo "  logs: docker logs -f $NAME"
