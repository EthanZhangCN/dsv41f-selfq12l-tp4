# DeepSeek-V4.1-Flash SELFQ12L 部署指南（SM80 / CMP170HX / TP4）

本文档是**独立的复现指南**，从零开始部署一套 EXL3 混合精度的 DeepSeek-V4.1-Flash
推理服务。最终性能：counting c1 = 539 tok/s（达原生 tp4pure 85%），counting c4
聚合 1322 tok/s（**反超 tp4pure 102%**），prose c1 224 tok/s（97%）。

目标读者：已经有一批 SM80 GPU（如 CMP170HX），想在保留矿工共存的前提下部署
DeepSeek-V4.1-Flash。

---

## 1. 硬件 / 软件前提

### 1.1 GPU

- **4 块 SM80 GPU**（实测 CMP170HX 80GB × 4）
- 支持 P2P（PCIe 或 NVLink 均可，P2P 必须可用——若 driver 升级后丢失需重新打 patch）
- 每卡至少 ~78GB 可用（GPU_UTIL=0.95，留 ~4GB 给矿工/其他进程）

### 1.2 Host

- Linux x86_64，内核 ≥ 5.15
- Docker + nvidia-container-toolkit
- 至少 **200 GB host RAM**（engram cpu_offload 需要 ~94GB pinned host memory）
- 至少 1 TB 可用 NVMe SSD（模型权重 + cache）
- 充足的 NUMA 内存带宽（TP4 all-reduce 走 PCIe）

### 1.3 软件版本

- Docker 镜像：`ghcr.io/canoziia/vllm-sm80:latest`
  - vLLM 0.34.0rc1.dev897+g9c1d45c21
  - torch 2.14.0+cu130
  - 内置 dsv41 SM80 优化补丁（tp4_fused profile）
- exllamav3（源码 + 重编译的 exllamav3_ext.so，对 torch 2.14 sm80）
- vllm-exl3 plugin 0.5.0

---

## 2. 目录约定

```
/SSD/models/
├── DeepSeek-V4.1-Flash-1017/                  # 原生权重（基线）
├── DeepSeek-V4.1-Flash-1017-SELFQ16L/         # 16 层 EXL3 自量化（中间产物）
└── DeepSeek-V4.1-Flash-1017-SELFQ12L/         # 最终 12 层 EXL3（部署目标）

/home/zzz/Documents/LLM/dsv41f/pp4hybrid/      # 部署主目录
├── start_selfq_12l_tp4pure.sh                 # 生产启动脚本
├── scripts_assemble_selfq12l.py               # SELFQ12L 组装脚本
├── repos/
│   ├── exllamav3/exllamav3/                   # exllamav3 源码包
│   └── vllm-exl3/src/vllm_exl3/               # vllm-exl3 plugin
├── torch_ext_cache/py312_cu130_sm80torch214/
│   └── exllamav3_ext/exllamav3_ext.so         # 重编译的 exllamav3 ext
├── plugin_distinfo/vllm_exl3-0.5.0.dist-info/ # plugin entry_points 元数据
├── conversion1017/kaka-stack/overlay-sm80/
│   └── vllm/model_executor/model_loader/weight_utils.py  # 打补丁的 weight_utils
├── cache-tp4pure/                             # triton/tilelang/tmp 缓存
└── bench-results-tp4pure-engine-1m/           # 本次 benchmark 结果
```

---

## 3. 模型准备：组装 SELFQ12L

`SELFQ12L` = layers 16-27 routed experts 用 EXL3 ~2.9bpw（12 层），layers 28-31
回退 native MXFP4。其余 28 层保持原生 FP8/FP4。

### 3.1 前提：已有 SELFQ16L

如果还没有 SELFQ16L，需要先按 §9e（README.md）跑自量化。本文档假设
`/SSD/models/DeepSeek-V4.1-Flash-1017-SELFQ16L/` 已存在。

### 3.2 运行组装脚本

```bash
cd /home/zzz/Documents/LLM/dsv41f/pp4hybrid
python3 scripts_assemble_selfq12l.py
```

输出：

```
selfq EXL3 keys: 13824 (expect 12*384*3*4=13824)
native keep=... (dropped ... routed)
symlinked ... native shards
merged index: ... keys
quantization_config.json: source_layers=28, bits=3, layer_bits={...}
config.json written
SELFQ12L-ASSEMBLED /SSD/models/DeepSeek-V4.1-Flash-1017-SELFQ12L
```

该脚本**只做 symlink 不复制**，~3 分钟完成。

---

## 4. 启动服务

### 4.1 前置检查

```bash
# GPU 0-3 必须空闲
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i 0,1,2,3
# 期望: 每卡 < 100 MiB

# 矿工如果还在跑,先确认 GPU_UTIL=0.95 给矿工留了 ~4GB/卡
# 现有容器如果占 GPU 0-3,先 stop（按规则不 rm）
docker ps --filter "name=dsv41" --format "table {{.Names}}\t{{.Status}}"
```

### 4.2 启动

```bash
cd /home/zzz/Documents/LLM/dsv41f/pp4hybrid
bash start_selfq_12l_tp4pure.sh
```

默认参数：
- GPU：0,1,2,3（TP=4）
- 端口：9009
- MAX_MODEL_LEN：1048576（1M 上下文）
- MAX_SEQS：32
- KV_GB：2.2
- GPU_UTIL：0.95

启动时间 **~9 分钟**（engram cpu_offload pin 23.6GB × 4 + cudagraph capture 33s）。

### 4.3 关键环境变量（脚本默认）

| 变量 | 值 | 作用 |
|---|---|---|
| `VLLM_EXL3_COOP` | `1` | 启用 `exl3_moe_coop` 快速路径，**+25%** |
| `VLLM_EXL3_MOE_TP_ALIGN` | `128` | Hadamard 块对齐，**不开会 gibberish** |
| `VLLM_EXL3_MOE_TP_ROTATE` | `1` | per-layer chunk 轮换平衡 shard，**+4.5%** |
| `VLLM_EXL3_FAT_THRESHOLD` | `2048` | 关闭 fat path（TP shard 上 N%128!=0 会崩） |
| `DSV41_SKIP_WEIGHT_RE` | 见脚本 | 让 EXL3 quant method 接管 16-27 层 routed experts |
| `TORCH_CUDA_ARCH_LIST` | `8.0` | 只编 sm_80 kernel |
| `VLLM_DSV41_OPT_PROFILE` | `auto` | 自动 resolve 到 `tp4_fused` |

### 4.4 自定义启动（覆盖默认）

```bash
# 改 GPU / 端口
GPUS=4,5,6,7 PORT=9016 bash start_selfq_12l_tp4pure.sh

# 关 COOP 回退到慢速
VLLM_EXL3_COOP=0 bash start_selfq_12l_tp4pure.sh

# 改上下文（不推荐改小）
MAX_MODEL_LEN=262144 bash start_selfq_12l_tp4pure.sh
```

---

## 5. 验证

### 5.1 就绪检查

```bash
# 等服务就绪（~9 分钟）
for i in $(seq 1 30); do
  st=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:9009/v1/models)
  if [ "$st" = "200" ]; then echo "READY"; break; fi
  sleep 20
done

# 验证 max_model_len
curl -s http://localhost:9009/v1/models | python3 -m json.tool | grep max_model_len
# 期望: "max_model_len": 1048576
```

### 5.2 冒烟测试

```bash
curl -s -X POST http://localhost:9009/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "prompt": "The capital of France is",
    "max_tokens": 20,
    "temperature": 0
  }' | python3 -m json.tool
# 期望: 输出包含 "Paris"
```

### 5.3 速度 benchmark

```bash
cd /home/zzz/Documents/LLM/dsv41f/canoziia-pp6
VLLM_API_KEY=dummy node scripts/benchmark-vllm.mjs \
  --mode counting --concurrency 1,4,8 \
  --base-url http://127.0.0.1:9009 \
  --model DeepSeek-V4.1-Flash \
  --output /tmp/counting.jsonl

VLLM_API_KEY=dummy node scripts/benchmark-vllm.mjs \
  --mode code --concurrency 1,4,8 --max-tokens 1500 \
  --base-url http://127.0.0.1:9009 \
  --model DeepSeek-V4.1-Flash \
  --output /tmp/code.jsonl

VLLM_API_KEY=dummy node scripts/benchmark-vllm.mjs \
  --mode prose --concurrency 1,4,8 --max-tokens 600 \
  --base-url http://127.0.0.1:9009 \
  --model DeepSeek-V4.1-Flash \
  --output /tmp/prose.jsonl
```

### 5.4 期望结果

| 模式 | c1 | c4 | c8 |
|---|---|---|---|
| counting | **539** | **326（聚合 1322）** | 188（聚合 1509） |
| code | 448 | 235（聚合 958） | 142（聚合 1192） |
| prose | 224 | 140（聚合 567） | 105（聚合 847） |

如果 c1 counting 低于 500，先检查：

1. `docker exec dsv41-selfq-12l-tp4pure env | grep COOP` —— `VLLM_EXL3_COOP=1` 是否生效
2. `docker logs dsv41-selfq-12l-tp4pure 2>&1 | grep "EXL3 aligned"` —— shard 是否 640/640/512/512
3. `docker logs dsv41-selfq-12l-tp4pure 2>&1 | grep "Mean acceptance"` —— spec decode accept 是否 ~5.95

---

## 6. 故障排查

### 6.1 启动失败：gibberish（输出乱码）

**症状**：模型启动后输出 ` imb`、空格等无意义 token，logprob ~-3.3。

**根因**：`VLLM_EXL3_MOE_TP_ALIGN=128` 没设，TP shard 切在 Hadamard 块中间。

**修复**：确认启动脚本含 `-e VLLM_EXL3_MOE_TP_ALIGN=128`。

### 6.2 启动失败：`unpacked N dimension must be divisible by 128`

**症状**：prefill 阶段崩溃。

**根因**：`VLLM_EXL3_FAT_THRESHOLD` 太低，expert 走 fat path 在 TP shard 上 N=576
不是 128 倍数。

**修复**：确认 `-e VLLM_EXL3_FAT_THRESHOLD=2048`，关闭 fat path。

### 6.3 启动失败：CUDA OOM

**症状**：torch OOM，提到 free/total。

**可能原因**：
1. GPU 0-3 已被其他进程占用 → `docker ps` 看是否有别的 vllm 实例
2. `engram.cpu_offload=false` 但显存不够 → 保持默认 `cpu_offload=true`
3. `KV_GB` 设太大 → 保持 2.2

### 6.4 启动慢：~9 分钟正常

engram cpu_offload 需要 pin 23.6GB × 4 worker 的 host memory，cudagraph capture
33-36s。如果超过 15 分钟还没 ready，看 `docker logs -f dsv41-selfq-12l-tp4pure`。

### 6.5 内存爆掉（host RAM）

**症状**：系统卡死，OOM killer 杀进程。

**根因**：同时起了多个 vllm 实例，每个 engram offload 占 ~94GB pinned host memory。

**修复**：任何时刻**只跑一个** EXL3 实例。如果不小心启了多个：
```bash
docker ps --filter "name=dsv41" --format "{{.Names}}" | xargs -I {} docker stop {}
```

### 6.6 速度只有 380-400 tok/s

**根因**：`VLLM_EXL3_COOP=0`（默认关）。

**修复**：确认启动脚本含 `-e VLLM_EXL3_COOP=1`（或 env 覆盖）。

### 6.7 速度只有 180-200 tok/s

**根因**：矿工在同 GPU 抢算力 + `VLLM_EXL3_MOE_TP_ROTATE=0`。

**修复**：开 ROTATE=1（脚本默认开）。

---

## 7. 回滚

### 7.1 回滚到旧生产（gnmac11）

```bash
docker stop dsv41-selfq-12l-tp4pure
docker start ds41-gnmac11-tp4-gpu0123-RETIRED
```

### 7.2 完全清理（不推荐）

```bash
# 按规则不 rm 容器
docker stop dsv41-selfq-12l-tp4pure

# 如需删除模型
rm -rf /SSD/models/DeepSeek-V4.1-Flash-1017-SELFQ12L
# （只是 symlink 集合，删除不影响 SELFQ16L 和原生权重）
```

---

## 8. 性能优化路径（已尝试）

| 路径 | 效果 | 状态 |
|---|---|---|
| `VLLM_EXL3_COOP=1` | **+25%** | ✅ 已默认启用 |
| `VLLM_EXL3_MOE_TP_ROTATE=1` | +4.5%（miner 场景） | ✅ 已默认启用 |
| 16L → 12L（减 EXL3 层数） | +2% | ✅ 已采用 |
| `MAX_MODEL_LEN` 262K → 1M | -2%（速度代价） | ✅ 已采用 |
| `engram.cpu_offload=false` | OOM 启不来 | ❌ 不可行 |
| `MAX_SEQS` 8/1 | 无影响 | ❌ 无效 |
| shard 不均（640/640/512/512） | 仅 ~5% | ❌ 不是主因 |

## 9. 进一步优化方向（未做）

按预期 ROI 排序：

1. **修 `p2b_batched.cu` 模板兼容性，编译 `vllm_exl3_c`**：
   - 当前 `exl3_gemv_kernel<BITS, false, CB, 0, 0, false>` 6 参数模板与
     exllamav3 ≥ 1.5 的 7 参数模板不匹配
   - 修复后 `VLLM_EXL3_MOE_KERNEL=native` 可走 `_apply_native_fused_moe`
   - 预计收益：剩余 15-25% 差距的大部分

2. **重新量化 SELFQ12L 为 K=4（~4.5bpw）**：
   - 减少 dequant 计算
   - 代价：显存多 ~10GB/卡
   - 需要重跑量化（不在 symlink 复用范围）

3. **改 EXL3 kernel**：
   - 合并 dequant + Hadamard + GEMM 成单 kernel
   - 消除 host sync（当前 fat-chunk slicing 走 `.item()` host sync）
   - 需要 CUDA 工程

---

## 10. 参考

- 完整排查日志：同目录 `README.md` §9-§13
- benchmark 数据：`bench-results-tp4pure-engine-1m/{counting,code,prose}.jsonl`
- vllm-exl3 plugin：`repos/vllm-exl3/src/vllm_exl3/exl3.py`
- tp4pure 基线：`../tp4-pure-g4567-test/serve.sh` + `bench-results/`

---

**维护记录**：2026-12-03 初版。实测硬件 4×CMP170HX，软件 vllm-sm80:latest。
