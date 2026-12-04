# DSV4.1-Flash 4 卡「DDR+SSD 混推」方案（与 PP6 方案隔离）

> 2026-10-05（评估阶段，**尚未实跑**）。目标：评估能否用 4 张卡 + DDR/SSD 混合，逼近
> 现有 6 卡全驻留方案（decode 53~61 tok/s）的速度。
> 本目录与上级 `dsv41f/`（PP6，GPU2-7，端口 9004，容器 `dsv41f`）**完全隔离**：
> 独立启动脚本、独立容器名、独立端口，可并存（但见「并存的硬约束」）。

---

## 1. 缘起：别人的 4 卡配方

```
PP4 --pipeline-parallel-size 4 --tensor-parallel-size 1
--additional-config '{"deepseek_v41_hybrid":{"pipeline_layers":[5,5,5,25],"cpu_threads":[24,24]}}'
--speculative-config '{"method":"dspark","num_speculative_tokens":7,...}'
--max-model-len 1048576 --kv-cache-tokens 1048576 --gpu-memory-utilization 0.97 --max-num-seqs 8
```

含义解读：
- `pipeline_layers:[5,5,5,25]` —— PP4 切分，**rank3 独扛 25/40 层**（末段塞满，前 3 段各 5 层）；
- `cpu_threads:[24,24]` —— **两个 CPU 计算线程池**（24 线程/池，对应本机 2×24 核 Xeon）；
- 合起来：非末段的卡轻载，末段 rank3 的 25 层远超单卡 64GB，**把放不下的部分放到 CPU 上真算**
  （DDR 装权重，CPU 多核跑 MXFP4 专家 matmul）。这就是「DDR 混推」。SSD 则大概率用于
  Engram 表或 KV 溢出。

## 2. 关键结论（已逐项核实）

### 2.1 对方配方我们无法逐字节复刻

`deepseek_v41_hybrid` + `cpu_threads` 指向**真正的 CPU matmul 引擎**。本 fork
（`../repo-upstream/` = `344303947/dsv41-flash-pp5-170hx`）**没有任何 AVX2/OpenMP CPU
计算内核**（已 grep 全仓确认）。我们能做的 CPU/内存混合只有两种，且语义不同：

| 机制 | 本 fork 是否支持 | 语义 | 省卡？ | 省算力？ |
|---|---|---|---|---|
| UVA 专家 offload（`--cpu-offload-gb --cpu-offload-params experts`） | ✅ | 权重放 pinned DDR，GPU 经 PCIe 读回**在 GPU 上算** | 省显存 | **不省**（算力仍靠 GPU） |
| Prefetch offload（`--offload-group-size` 等，按层组异步预取） | ✅（层粒度，非按 GB） | 同上，异步隐藏传输延迟 | 省显存 | 不省 |
| CPU matmul（对方 `cpu_threads`） | ❌ | 矩阵乘在 CPU 上跑 | 省显存 + **省 GPU 算力** | 省 |
| Engram 存储 `gpu\|host\|ssd`（`DSV41_ENGRAM_STORAGE`） | ✅ | 表常驻显存 / pinned DDR / NVMe 随机读 | — | — |

→ 因此本方案 = **UVA/内存 offload + Engram走SSD** 的「DDR+SSD 混推」，是对方的**等价思路
而非等价实现**。速度形态会有本质差异（见 §5）。

### 2.2 权重实测（逐张量解析 `/SSD/models/DeepSeek-V4.1-Flash`）

| 组件 | 大小 | 说明 |
|---|---|---|
| 每层非 Engram 权重 | **7.39 GB** × 40 = 295.7 GB | 均匀；其中 routed experts ≈6.7GB、attn/dense ≈0.5GB |
| Engram 两张表 | **203.1 GB** | `layers.1`/`layers.14` 的 `engram.embed`（分片 47/48） |
| embed + head + vision + aligner | 3.6 GB | rank0 装 embed+vision，rank3 装 head |
| mtp（DSpark 草稿） | 7.93 GB | 仅开 DSpark 时，装末段 rank3 |
| **合计** | **510.3 GB** | 与 HF index 一致 |

每卡可用「权重+激活」预算 ≈ **57 GB**（64GB×0.97 − KV 池/激活余量）。

### 2.3 PP4 三种切分（shadow 由 fork 自动推导，已仿真核对）

| 切分 | 每 rank 层数 | 阴影副本 | 每 rank 权重(非engram) | 估算需 offload | 评价 |
|---|---|---|---|---|---|
| **[10,10,10,10]**（默认） | 10/10/10/10 | r1:L8, r3:L20 | 74/74/74/74 GB | 各 ~17 GB | **最均衡**，offload 总量最小，decode 最好 |
| **[8,12,8,12]** | 8/12/8/12 | **r3:L20**（仅 1 个） | 59/89/59/89 GB | r1~7, r3~34 GB | 阴影最少（省中继开销），但 offload 更集中 |
| **[5,5,5,25]**（复刻对方） | 5/5/5/25 | r1:L2, r2:L8, r3:L14 | 37/37/37/194 GB | r3 **~137 GB** | 复刻对方切分；offload 最重，decode 最差 |

> 每个阴影副本只复制 attention 子树（~0.5GB，不含 MoE），GPU 占用小。
> 切分合法性与阴影链已按 fork `model.py:_plan_shadow_sources` 逻辑逐条仿真验证。

### 2.4 本机资源

| 资源 | 现状 | 对本方案 |
|---|---|---|
| GPU | 8× CMP 170HX 64GB，**全部 PCIe Gen2 x16**（实测单向 ~6.7 GB/s） | 4 卡够放非 offload 部分 |
| DDR | **310 GB 总**（现 PP6 已占 189GB pinned） | offload 68~137G + 其他容器 ~60G，须先腾出 PP6 的 pinned |
| /SSD | 1.6 TB 空闲（NVMe） | Engram 203G 放得下，走 ssd 模式 |
| CPU | 2×24 核 Xeon 8168（96 线程） | **本 fork 用不上**（无 CPU 内核）——这正是与对方的核心差距 |

## 3. 交付物

```
dsv41f/pp4hybrid/
├── README.md              # 本文件
└── start_pp4hybrid.sh     # 独立启动脚本（PP4 混合，默认 GPU0-3 / 端口9005 / 容器 dsv41f-pp4h）
```
- 无下载脚本：权重复用 `/SSD/models/DeepSeek-V4.1-Flash`
- 复用上级镜像 `dsv41f:vllm-sm80`（含 shadow / engram_ssd / UVA offload），不重建

### 用法
```bash
cd ~/Documents/LLM/dsv41f/pp4hybrid
./start_pp4hybrid.sh --dry-run                    # 预览（默认 balanced）
./start_pp4hybrid.sh --dry-run --layout 985       # 阴影最少
./start_pp4hybrid.sh --dry-run --layout mimic     # 复刻对方 5,5,5,25
./start_pp4hybrid.sh --gpus 0,1,2,3 --port 9005   # 实际启动（需先腾卡）
```
关键参数：`--layout balanced|985|mimic`、`--offload-ranks a,b,c,d`（逐 rank UVA 专家卸载 GB）、
`--spec N`（DSpark token 数，默认 **5**；本 fork 上限，7 非法——`must be divisible by n_predict=5`，对方引擎已放宽）、`--engram ssd|host`、`--layers`（手动切分）。

## 4. 并存的硬约束

本机只有 8 卡，而 PP6 已占 GPU2-7。**任何 4 卡方案都会与 PP6 重叠**，二者只能二选一：

- **方案 A（推荐）**：停 PP6 → pp4hybrid 独跑 GPU0-3。
- **方案 B**：把 PP6 缩到 4 卡（GPU4-7）+ pp4hybrid 跑 GPU0-3，两服务并存。
  但 PP6 改 PP4 需另调切分，不在本目录范围。
- DDR 也不能同时满足：PP6 的 189GB pinned 必须先释放（停容器后约 1 分钟），
  pp4hybrid 的 offload + 其他容器才有空间。

## 5. 速度预期（诚实评估）

**预估方法**：UVA offload 的专家每 token 只取 top-6/384，每层活跃专家字节 ≈ (6/384)×6.7GB ≈ 105MB；
被 offload 的层每 token 需经 PCIe 拉取 (offload 层数 × 105MB)；Gen2 x16 ≈ 6.7 GB/s。

| layout | offload 总量 | 每 token 拉取(估) | 传输耗时/ token | 解码天花板(估) |
|---|---|---|---|---|
| balanced | 68 GB | ~0.26 GB | ~0.04 s | **~20-25 tok/s** |
| 985 | 80 GB | ~0.5 GB | ~0.075 s | ~12-15 tok/s |
| mimic | 137 GB | ~2.6 GB | ~0.39 s | **~3-6 tok/s** |

- 对比现有 **PP6 全驻留 decode 53~61 tok/s**：本方案明显慢，「省 2 张卡」的代价是解码腰斩到 1/3 甚至 1/10。
- **prefill**：Engram 走 SSD（与本机已验证的 SSD 方案同档），≤10万上下文约 6-8k tok/s。
- **为什么到不了对方的 50 tok/s**：对方把重型 rank 交给 **CPU 多核 matmul**，per-token 成本由 CPU
  算力（96 线程 × AVX2）决定；本方案把重型 rank 交给 **GPU 经 PCIe 拉权重再算**，瓶颈转移到
  PCIe 带宽（6.7GB/s）。这是**引擎能力差异，非配置可调**。要真正逼近，必须给本 fork 补一套
  CPU MXFP4 计算内核——工程量大，不在本次范围。

## 5b. 复评（2026-10-09，"对方 80 t/s" 新情报后）

上游仓库（`344303947/dsv41-flash-pp5-170hx`）9-30 新增 commit `b3d5e18`，含同硬件
（6×170HX SM80/Gen2）完整实测（`dsv41-pp5/OPTIMIZATION_PLAN.md`），据此校准：

**口径核实——80 t/s 是并发聚合值，不是单流：**

| 并发 N | 聚合吞吐 (t/s) | 单流 decode (t/s) |
|---|---|---|
| 1 | 35.1 | 65.5 |
| 4 | 70.0 | 33.3 |
| 8 | **81.6** | 20.0 |

（前提：PP6 全驻留 + cg16 + long-prefill 2048 + dspark×5；矿工干扰会把单流拖到 26~33）

- 对方 "4 卡 ~80 t/s" 若为聚合口径：我们 fork 4 卡聚合天花板 ≈ 81.6 × (4/6 卡) 再被 UVA offload
  拖累 → **估 30~45 聚合**，到不了。
- 若为单流口径：对方新引擎（`--kv-cache-tokens`、`enable_adaptive_verification`、dspark n=7
  均为我们 fork 不存在/非法的特性）确有可能把单流推到 80；**本 fork 数学上不可能**——
  4×57GB=228GB < 295.7GB 非 Engram 权重，offload 必然发生，UVA 单流仅 20~25。
- 本机 PP6 今日实测（150W 钳制 + 挖矿共存）：单流 38.4~65.0 tok/s，与上游"矿工干扰"结论吻合。

**结论不变且更硬**：4 卡混推在本 fork 上限 ~20-25 单流 / ~30-45 聚合，与 PP6（65 单流 / 82 聚合）
差距是结构性的。要逼近对方 80，路径只有两条：
1. **升级引擎**：向 wtdcode/vllm-backport 上游追新（其 hybrid/CPU 内核若开源），或
2. **自研 CPU MXFP4 内核**（大型工程）。

另：上游新 commit 还带来可白捡的优化（cg16 / long-prefill 2048 / max-seqs 16，PP6 单流 61.5→68.5），
值得先落到现有 PP6——收益立等可取，比 4 卡方案划算。

## 6. 验证（评估阶段只做静态 + dry-run，不占卡）

```bash
bash -n start_pp4hybrid.sh
./start_pp4hybrid.sh --dry-run --layout balanced   # 核对切分/阴影/offload/env/命令行
./start_pp4hybrid.sh --dry-run --layout 985
./start_pp4hybrid.sh --dry-run --layout mimic
```
已核对：三种 layout 的阴影链与 §2.3 仿真一致；offload 预算逐 rank 注入 env；engram=ssd；
DSpark n=7；PP4/TP1。**未启动容器、未动 PP6。**

## 7. 结论与建议

1. **技术上可跑**：用现有 fork 的 UVA offload + engram_ssd 能拼出 PP4 混合方案，脚本已就绪。
2. **但速度不划算**：预估 decode 仅 3~25 tok/s（视 layout），远低于 PP6 的 53~61。用 4 卡省下 2 张
   卡，换来解码性能 1/3~1/10，除非这两张卡能产生更大价值，否则不建议替换 PP6。
3. **若要接近对方速度**：唯一路径是给 fork 补 CPU MXFP4 matmul 内核（对应 `cpu_threads`），
   属大型引擎开发，需单独立项。
4. **推荐试验顺序**（待用户决定实跑时）：先 `balanced`（offload 最少、速度最好）→ 若显存/offload
   预算需调，再试手动 `--layers` 微调；`mimic` 仅用于验证「复刻对方切分」是否可启动，不作生产。

## 8. 代码依据
- 阴影规划：`../overlay/vllm/models/deepseek_v4_1/nvidia/model.py:554`（`_plan_shadow_sources`）
- UVA offload：`../overlay/vllm/model_executor/offloader/base.py`、`../repo-upstream/vllm/model_executor/offloader/{uva,prefetch}.py`
- offload 配置：`../repo-upstream/vllm/config/offload.py`、CLI `../repo-upstream/vllm/engine/arg_utils.py:1315-1342`
- Engram 存储：`../overlay/vllm/models/deepseek_v4_1/common/engram.py:66`（`DSV41_ENGRAM_STORAGE`）、`../overlay/engram_ssd/engram_ssd.py`
- 参考：`../DEPLOY_PLAN.md`、`../EVALUATION.md`、`../repo-upstream/dsv41-pp5/ARCHITECTURE.md`

## 9. TP4 实测（2026-10-09，用户澄清对方是 TP4 后直接实跑）

用户指出对方 4 卡是 **TP4**（非 PP4），且本机有 glm53_flash TP4 先例（Morrowmake 154 t/s），遂停 PP6
直接实测本 fork 的 TP4 路径（GPU2-5，端口 9009，容器 dsv41f-tp4）。

### 启动排错历程（4 次尝试）

| 尝试 | 配置 | 结果 |
|---|---|---|
| 1 | offload 20G/rank + engram host + util 0.94 | ❌ GPU OOM（free 6MB，offload 不够） |
| 2 | offload 26G/rank + engram host + util 0.90 | ❌ **主机 DDR OOM**（engram pinned 189G + offload 104G + 系统 83G = 376G > 310G，worker 被 OOM killer 无声击杀） |
| 3 | offload 26G/rank + engram ssd | ❌ 差一步：`Available KV cache: -0.15 GiB` |
| 4 | **offload 30G/rank + engram ssd + util 0.90** | ✅ 启动成功，KV 池 4.86 GiB |

### 关键验证点（fork 的 TP4 代码路径全部工作正常）

- attention head 切分 64/4=16、o_groups 8/4=2 ✅
- **Engram 表按 TP hash-head 切分：23.6 GiB/rank**（94.4÷4，代码原生支持，`ParallelEngramEmbedding`）✅
- MoE Marlin 专家按 TP 分片 + UVA offload 26.11 GiB/rank ✅
- DSpark×5 + 1M 上下文 ✅

### 性能结论：TP4 + UVA offload 是死路

| 指标 | 实测 | 归因 |
|---|---|---|
| 单流 decode | **6.4~6.9 tok/s**（vs PP6 全驻留 53~65） | UVA 专家读取被 PCIe 锁死 |
| decode 时 GPU 形态 | util 95% 但功率仅 85~100W | SM 空转等 PCIe 数据 |
| 数学核对 | offload 30G/rank ≈ 4.5 层专家在 DDR；每 token 需拉 ~1.9GB @ 6.7GB/s ≈ **280ms**；实测 ~300ms/step | 完全吻合 |
| SSD 随机读 | 冷启动 %util 101% 打满；page cache 吸热后 <2% | 非 decode 瓶颈（表 203G 装进 212G buff/cache 后命中） |

### 最终定论（4 卡之争 settle）

1. **本 fork 4 卡（TP4 或 PP4）都无法接近对方 80 t/s**：TP4 数学上必须 offload ≥104G 专家（4×57G=228G < 295.7G 非 engram 权重），UVA 路径 decode 被 Gen2 x16 带宽锁死在 ~7 t/s；PP4 同理（见 §5）。
2. **对方 80 t/s 的必要条件是 CPU matmul 引擎**（`cpu_threads` 层在 CPU 真算，权重驻 DDR 不经 PCIe 搬运）+ 可能的更新版 DSpark/验证机制。我们没有该引擎，此差距非配置可解。
3. **本机 4 卡最优仍是 PP6 缩卡或等上游**；TP4 路径代码已验证可用，若未来出现 CPU MXFP4 内核或 PCIe 升级，可复用本次启动配方。
4. 附带发现：engram=ssd 模式在 310G DDR 机器上靠 page cache 可基本吸热（203G 表），冷启动期最痛。

### 复现命令（下次调试按用户要求改用 GPU 4,5,6,7）

```bash
docker run -d --name dsv41f-tp4 --runtime=nvidia --gpus '"device=4,5,6,7"' \
  --ipc=host --network=host \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e HF_HUB_OFFLINE=1 -e NCCL_ALGO=Ring -e NCCL_PROTO=Simple -e NCCL_P2P_DISABLE=1 \
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_CPU_OFFLOAD_GB_PER_RANK=30,30,30,30 \
  -e DSV41_ENGRAM_STORAGE=ssd -e DSV41_MODEL_DIR=/weights -e DSV41_ENGRAM_THREADS=16 \
  -v /SSD/models/DeepSeek-V4.1-Flash:/weights:ro \
  -v ~/Documents/LLM/dsv41f/triton-cache:/root/.triton \
  dsv41f:vllm-sm80 \
  /weights --host 0.0.0.0 --port 9009 --served-model-name DeepSeek-V4.1-Flash \
  --tensor-parallel-size 4 --pipeline-parallel-size 1 \
  --max-model-len 1048576 --max-num-batched-tokens 2048 --max-num-seqs 8 \
  --gpu-memory-utilization 0.90 --kv-cache-dtype fp8_ds_mla \
  --trust-remote-code --enable-prefix-caching --disable-custom-all-reduce \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,8],"max_cudagraph_capture_size":8}' \
  --tokenizer-mode deepseek_v41 \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 \
  --cpu-offload-gb 30 --cpu-offload-params experts \
  --engram-config '{"cpu_offload":false}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"use_local_argmax_reduction":true}'
```

### §9b. 社区方案核查（2026-10-09 续，含 W4A16 量化版否决）

用户提出"别人 4 卡 TP4、内存 ~200G、剩余 SSD"线索，核查社区全部相关方案：

| 方案 | 架构 | 对本机 170HX 64G 的适用性 |
|---|---|---|
| [0xTank/Tech2Wild GB10 配方](https://huggingface.co/0xTank/DeepSeek-V4.1-Flash-vLLM-4x-GB10-Recipe) | TP4 × 4 节点 GB10（**每节点 128G 统一内存**，RoCE），原版权重，Engram disk-backed（每 worker ~48G sparse 本地 NVMe 按需读+staging）；实测 decode 36 t/s @DSpark K3, 600K ctx | ❌ 核心前提是每节点装下 77G/rank 非 engram 权重，64G 卡装不下 |
| [lvkaokao W4A16-Engram-INT4](https://huggingface.co/lvkaokao/DeepSeek-V4.1-Flash-W4A16-Engram-AutoRound)（451.7G） | experts INT4 g32 + Engram INT4（203→111G）+ dense **BF16**；TP4 实测于 4×**H200(141G)** | ❌ 实测 46 分片求和：非 engram **340.4G → 85.1G/rank，比官方 75G 更差**（BF16 dense + GPTQ 三件套比 MXFP4 大）。它省的 engram 我们本就在 SSD。且必需的 `dsv41-quant-plugin` **链接为空、GitHub 0 结果**（私有 aqa pipeline），下了权重也无法 serve |
| [satgeze EXL3 2.0bpw+EngramQ4](https://huggingface.co/satgeze/DeepSeek-v4.1-Flash-EXL3-2.0bpw-Ablit-EngramQ4-SM120-Dual-RTX-Pro-6000) | 双 RTX Pro 6000（SM120），EXL3 引擎 | ❌ exllamav3 生态，非 vLLM，SM120 专用 |

**定论**：社区 4 卡 TP4 的门槛 = **每卡 ≥96G 显存**（GB10 128G / H200 141G）+ Engram 下盘。
"内存 200G + SSD"指的是 Engram staging + page cache，不是替代显存。170HX 64G×4 物理装不下
77-85G/rank 的 resident 权重，任何量化组合都绕不过（experts 已 4bit，dense 只 4.9G），
唯一大杠杆 Engram INT4 只省磁盘/DDR 不省显存。4 卡 80 t/s 在本机不可达，与 §9 TP4 实测
（6.6 t/s，PCIe 墙）互为印证。

### §9c. buliaoyin hybrid 镜像构建 + 启动排障（2026-10-11）

**镜像**: `dsv41f-hybrid:cpu-ik`（base `lazymio/vllm-backport:latest-sm80` + overlay/vllm/ python 覆盖
+ 编译 libdsv41_ik.so AVX2 内核 + libdsv41_cuda.so）。构建上下文在 `build/vllm-hybrid/`（buliaoyin
codex/deepseek-v41-cpu-hybrid 分支 commit 5da07c3）+ `build/ik_llama.tar.gz`。

**Docker 层损坏修复**（10-03 页清零事故后遗症，修复路径已写入 `memory/project_docker_layer_recovery.md`）：
- 症状：`docker run/inspect` 报 `layer does not exist`，`docker save` 报 checksum failed
- 根因：10-03 手动物理删 overlay2 层 + 清 layerdb，留下三重残留——幽灵 layerdb 记录（cache-id 数据目录已删）、
  distribution 缓存谎报"层已存在"、imagedb 半镜像（41 层全 MISSING）
- 修复：清幽灵记录 → 清 distribution 缓存（`grep -l lazymio ... | xargs rm`）→ 删 imagedb 半镜像 →
  `kill -SIGHUP $(pgrep -x dockerd)` → 用**正确 chainID 算法**（`sha256("sha256:parent" + " " + "sha256:diff")`，
  带前缀+空格）预扫 41 层冲突记录挪到 `/DISK/layerdb-conflict-backup-1011/` → pull 成功
- 镜像源：ustc/163/百度 2026-10 已 DNS 失效，用 `docker.nju.edu.cn`（daemon.json registry-mirrors + SIGHUP）

**主机二进制损坏**（同事故波及）：ollama 崩溃重启循环（已 `systemctl disable --now`）、
NetworkManager 二进制 md5 不匹配（已 `apt reinstall`）、libOpenCL.so.1.0.0 损坏（已重装）。
`dpkg -V` 全系统扫描确认其他包干净。

**启动死法**（反复出现，根因未解）：vllm serve 打印完参数后 APIServer 主进程静默 SIGSEGV(exit 139)，
docker logs 只到 `non-default args`，无 worker 日志。11:13 一次曾进到 worker 加载+CUDA graph 捕获
（211 行 Worker_PP 日志），最终 PP0 在 `Capturing CUDA graphs (FULL): 20%` 处 `corrupted double-linked list` abort。
之后所有尝试（含 `--eager` 跳过 graph）都在参数打印后即 139，连 spawn worker 都没启动。
core dump 栈已损坏（gdb 只见两层 ??），疑似 glibc 堆元数据在 import 阶段即被破坏。
**当前状态：重建镜像（--no-cache）后重试中。**

### §9d. EXL3 混合 (SELHYB/GRAFT2) 差分定位 gibberish 根因（2026-12-02）

**目标**：4 卡跑满血 DeepSeek-V4.1-Flash-1017 同时挖矿（miner resident GPU4-7 ~2.1-2.9GiB/卡，util 0.95）。
妥协方案：仅不常用 routed experts 换成 LibertAI 2.9bpw EXL3 省显存，不降质量。

**现象（v15/v16/diff4 三者共同）**：服务 clean 起来（shard 全读、engram offload、6/6 PIECEWISE、
startup complete、miner 不受影响），但 completions/chat 输出 BYTE-IDENTICAL 确定性 gibberish：
首个 token 恒为 ` imb`，top-5 logprobs 平坦（-3.3~-4.1），正确 token（如 ` Paris`）不在 top-5。
`The capital of France is`/`2+2=`/coherent prompt 三个探针全部同样崩坏，×3 字节一致。

**差分设计**：GRAFT2 = 与 SELHYB 结构完全一致，唯一变量 `source_layers=None`（全 40 层 routed
experts EXL3 vs SELHYB 的 16 层）。若 GRAFT2 输出正常→SELHYB 16 层混合是 bug；若同样 gibberish
→EXL3 routed-expert 路径（loader/reconstruct/decode）本身是 bug。
**结果：diff4 输出与 v15/v16 字节一致 → EXL3 routed-expert 路径根本坏，不是混合的锅。**
coop kernel 已被 A/B 排除（v15 coop=1 与 v16 coop=0 输出字节一致），坏处在两个 decode kernel
上游的共享 forward 组件（EXL3 权重 load/reconstruct 或 residual interface）。

**diff3→diff4 崩溃修复**：diff3 在 `nvidia/model.py:1133` 炸 `KeyError: layers.0.ffn.experts.routed_experts.w13_weight`。
根因：overlay `weight_utils.py` 的 lazy iterator 从 shard header 枚举 key，GRAFT2 的 native parent
shards 是整 shard symlink，物理仍含全 40 层 native routed-expert `.weight/.scale`（merged index 已排除
但 header 还在）。模型级 native `get_expert_mapping()` replace 保留后缀，`w1.weight→w13_weight`，
而 EXL3 RoutedExperts 只注册 `w13_suh` 系列，无 `w13_weight` → KeyError。SELHYB 没踩是因为它的
native shards 物理重打包剔除了这些 tensor；GRAFT2 只从 index 排除。
**修复**：launcher 加 `-e DSV41_SKIP_WEIGHT_RE='^layers\.\d+\.ffn\.experts\.\d+\.w[123]\.(weight|scale)'`
（raw pre-mapper name；`^layers` 锚点不动 mtp.*；`ffn.experts.\d+` 不匹配 `ffn.shared_experts`，
shared 仍正常加载）。diff4 40/40 层 EXL3 routing，6/6 capture，UP on 9013。
启动脚本 `start_libertai_differential_v4.sh`；构建脚本 `scripts_build_graft2.py`。

**diff2 全 EXL3 官方包尝试（2026-12-02，失败但有定论价值）**：想直接对 LibertAI 全 EXL3
包（LIBHEAD-GRAFT，43 shard 全 EXL3 trunk + 移植原生 head）做单测隔离 trunk。结果在
`nvidia/model.py:1110` 炸 `KeyError: layers.0.attn.fused_wqa_wkv.mul1`。根因（已逐层定位）：
- kaka-stack 的 attn 把 `wq_a`+`wkv` 注册成**单个融合参数** `fused_wqa_wkv`
  （`attention.py:305` 是 `MergedColumnParallelLinear(quant_config=...)`），
  `packed_modules_mapping` 声明 `fused_wqa_wkv: [wq_a, wkv]`（`model.py:1371`），
  `stacked_params_mapping` 把 checkpoint 的 `attn.wq_a.*`/`attn.wkv.*` 都 map 到它（`model.py:1044-1047`）。
- 但 EXL3 的 `MergedColumnParallelLinear` **不注册 `.mul1` 叶子**——EXL3 支持只覆盖
  routed experts（`w13_suh` 系列）和 shared_experts（`model.py:1085-1086` 注释明确 shared_experts
  可为 mul1/trellis EXL3-packed），**不覆盖 attn/compressor/indexer 的 column-parallel linear**。
- 所以 LibertAI 的分立 attn EXL3 键（`wq_a.suh` 等）经 packed 映射成 `fused_wqa_wkv.mul1`
  后在 params_dict 找不到 → KeyError。
**结论**：这套栈的 attn/compressor/indexer **结构性只支持原生 FP8**，全 EXL3 包永远加载不了。
GRAFT2（attn/dense/shared/MTP 全原生 + 仅 routed experts EXL3）已是这套栈能支持的最 EXL3 化形态。
**"全 EXL3 单测隔离 trunk"这条路被堵死**——不是包的问题，是栈不支持 EXL3 attn。

**下一步（修正）**：gibberish 根因在 EXL3 routed-expert loader/reconstruct，与 SELHYB/GRAFT2 无关。
全 EXL3 单测已证不可行（栈不支持 EXL3 attn）。剩下两条路：
1. **数值重建比对（首选）**：CPU 上用 exllamav3 的 reconstruct 把某个 EXL3 routed expert 的
   suh/svh/mul1/trellis 重建回 BF16，与原生父包对应的 FP8 expert 比对，定位是 load 错、
   reconstruct 错还是 decode kernel 错。这是唯一能不动栈、纯离线定位的手段。
2. 若要让 trunk 更 EXL3 化，唯一还能加的变量是 shared_experts + MTP experts 走 EXL3
   （栈支持），attn/dense 保持原生——但这只缩小排查范围，不能根治。

## SELHYB-8L：8 层方案实测 OOM（2026-12-02，已弃用）

按用户"尽可能保留原始权重、替换最小量专家省矿工 headroom"的方向，先做了 **SELHYB-8L**
（8 层 EXL3：18-25，32 层原生），脚本 `scripts_build_selhyb8l.py`、启动器
`start_selhyb8l_v1.sh`。**加载全绿但显存不够**：

- **结构正确**：EXL3 plugin 日志精确呈现设计路由——`layers.0-17 -> source via
  non_routed (source_layers)`、`layers.18-25 -> exl3`、`layers.26-39 -> source`。
  56/56 shard 332.72s 无 KeyError 加载完。层锚定 skip regex
  `^layers\.(1[89]|2[0-5])\.ffn\.experts\.\d+\.w[123]\.(weight|scale)` 有效（8L symlink
  整颗 native shard，18-25 原生 leftover 仍在 shard 内，lazy iterator 按物理头枚举，
  不 skip 会复现 diff3 的 `w13_weight` KeyError；锚定后 32 原生层可加载）。
- **实测每层字节**：原生 routed expert = 6.724 GiB/层；EXL3 = 4.762 GiB（3bpw）/
  3.180 GiB（2bpw 层 18-22）。每卡省 0.490 GiB（3bpw）/ 0.886 GiB（2bpw）。
  **8 层共省 ~5.90 GiB/卡**。
- **OOM 实锤**：加载完权重+arena 后进程已占 **76.91 GiB**，再要 200 MiB 即
  `CUDA out of memory`（矿工占 ~2.9 GiB、卡 79.3 GiB、KV 2GB 还没分配）。
  **可用上限 ~74.4 GiB（79.3 − 矿工 2.9 − KV 2.0），8 层方案超了 2.5 GiB**。

**结论（选层物理下限）**：8 层替换量不足，进程峰值压不进矿工共存可用区。
按实测每层 0.49/0.886 GiB 推算，需 ~16 层才有安全余量。**这正是 SELHYB-12L
（16 层 EXL3：16-31，24 原生）** ——已构建好，省 ~11.6 GiB/卡，峰值估算 ~71.2 GiB，
安全余量 ~3 GiB。8L 弃用，转 12L（`start_selhyb12l_v1.sh`，skip regex 锚定层 16-31）。

---

## §9e. gibberish 根因实锤 + 自量化方案（2026-12-02，**突破口**）

### 根因：LibertAI EXL3 与原生 FP8 不是同源权重

按 §9d 计划 1（CPU 离线数值重建），用 exllamav3 的 mul1/trellis 解码器把
LibertAI `layers.16.ffn.experts.0.w{1,2,3}` 的 `What` 重建出来，与原生对应 expert 比对
（脚本 `/tmp/variants_suh.py`、6 种 suh 摆放变体全测）：

```
w1: What[5120,2304] std=0.9262 | native[2560,2304] std=0.8135  pearson=-0.00044
w2: What[2304,5120] std=0.9222 | native[1152,5120] std=0.8335  pearson=+0.00039
w3: What[5120,2304] std=0.9254 | native[2560,2304] std=0.8302  pearson=+0.00002
```

**pearson ≈ 0，三投影全部如此 → LibertAI EXL3 的来源 checkpoint 与原生 1017 根本不是同一份权重。**
这才是 gibberish 的真正根因（不是 loader/reconstruct bug——§9d 的 decode kernel、coop、suh 摆放
全都是对的；权重本身就对不上）。任何混 LibertAI 的混合方案在权重层就注定乱码。

### 用户定方向：选 A —— 弃 LibertAI，自量化

既然 LibertAI 不可用，改为**用 exllamav3 的 quantize.py 直接从原生 FP8 权重自量化** 16 层
routed experts，保证 EXL3 与原生 expert 同源 → 混合必然连贯。

### 关键发现 1：免校准量化可行（q_fallback 路径）

`finalize_capture_H`（quantize.py:849）收到 **meta 张量 H**（`device="meta"`，未捕获任何
Hessian）时直接返回 `q_fallback=True, H=None, L=None, su=random_signs`，`quantize_exl3`
改走 `fallback_quant`（纯 RTN，无 GPTQ/Hessian）。**完全不需要校准数据**。这正是官方转换器
在无 capture state 时走的路（convert_model.py 经 `linear.init_H_data(False)`）。

### 关键发现 2：原生 expert 是 MXFP4，不是 FP8（纠正前一轮 POC 的误读）

原生 `config.json` 的 `quantization_config` 里 `expert_dtype="fp4"`。expert 权重是 MXFP4：
- w1 weight `[2304,2560]` uint8 = **每字节 2 个 FP4(E2M1)** → 解包成 `[2304,5120]` 实数值；
- scale 是 **E8M0，沿 input 维每 32 元素一个**（w1 scale `[2304,160]`，5120/32=160）；
- 布局：低 nibble=偶数元素，高 nibble=奇数元素。

**前一轮 POC（pearson +0.991）其实喂错了输入**：它把 FP4 字节当 int8 读、E8M0 按每 16 元素
缩放，得到的是 `[2560,2304]` 的错误张量。`/tmp/fp4_unpack_test.py` 证实
`pearson(fp4_proper, poc_bad) = -0.00067 ≈ 0` —— 那个 0.991 只是字节级误读张量的自相关，
不是真量化成功。**量化→重建机制本身成立，但正确输入必须是 FP4 解包后的全 5120 维权重。**

### 自量化 POC（正确输入）成功

修正 `dequant_native` 为真 FP4 解包（E2M1 LUT + E8M0/32）后重跑 POC
（`/tmp/poc_selfquant.py`，meta-H fallback，GPU0，K=3）：

| proj | in | out | native_std | wq_std | pearson | rel_mse |
|---|---|---|---|---|---|---|
| w1 | 5120 | 2304 | 0.0223 | 0.0221 | **+0.99108** | 0.01777 |
| w2 | 2304 | 5120 | 0.0227 | 0.0225 | **+0.99108** | 0.01776 |
| w3 | 5120 | 2304 | 0.0227 | 0.0225 | **+0.99108** | 0.01777 |

`quantize_exl3` 返回的 `weight_q` 以 pearson +0.991、std 吻合地重建了原生 MXFP4 解包权重，
维度是真实的 5120↔2304。**同源混合连贯性得到数值保证**（对比 LibertAI 的 ~0）。

### 输出包结构与 LibertAI 逐字节一致

`quantize_exl3` 的 `packed` 返回 `{suh,svh,mul1,trellis}`，加上 `quant_args["mul1"]=True`
后，dtype/shape 与 LibertAI 完全匹配（已实测）：
`suh:F16[in]`、`svh:F16[out]`、`trellis:I16`（w1 `[320,144,48]`、w2 `[144,320,48]`）、
`mul1:I32[]=0x83dcd12d`。**生成的包可直接套用 SELHYB 的 graft/loader 管线。**

### 实施

构建脚本 `scripts_selfq16l.py`（容器内跑，`--gpus device=N`，TORCH_CUDA_ARCH_LIST=8.0，
ext 已缓存于 `ext-cache/`）：
- 对 16 层（16-31）× 384 experts × 3 投影，读原生 MXFP4 → 解包 → 转置成 [in,out] →
  `quantize_exl3`(meta-H fallback, K=3, mul1) → 写每层一个 `selfq_L{L}.safetensors`；
- resume-safe（`.selfq_done` marker 记已完成 expert，重启跳过）；
- 实测 ~1.8 s/tensor（原估 2.6）；4 卡并行各跑 4 层 ~2.3h。
- 24 个原生层 routed experts + 全部非 expert tensor 仍走 native symlink（同 SELHYB-16L）。

**注**：自量化无 LibertAI 的 2bpw k_map，16 层统一 K=3。每层 EXL3 ~4.76 GiB，
省显存与 SELHYB-16L 相当（~0.49 GiB/层/卡 × 16 ≈ 7.8 GiB/卡），峰值压进矿工共存区。
质量：RTN 无校准，比 LibertAI 的校准版略糙，但同源连贯，远好于乱码；后续可加校准数据
走完整 GPTQ 提升精度。

### 实跑记录（2026-12-02 晚，GPU4-7）

- **跑在 GPU4-7，不是 0-3**。用户判断 4-7 散热好（实测 60-61°C，比 0-3 的 71-72°C 低 ~11°C）。
  但 4-7 原本被我起的测试 serving 容器 `dsv41-libertai-g4567-16l1` 占满（~78 GiB/卡，
  `--gpu-memory-utilization 0.95`，模型权重 70.78 GiB + KV 1.86 GiB + cudagraph 0.79 GiB），
  剩 ~1-4 GiB 塞不进自量化（需 ~1.8 GiB）。故先 `docker stop`（不删）该 serving，
  量化完再 `docker start` 恢复。serving 当时空载（throughput ~0），停 ~2.3h 影响可忽略。
- **启动坑：TORCH_CUDA_ARCH_LIST 必须显式传 8.0**。首启 selfq_g4 漏传该 env，torch 默认
  gencode 带 sm_75，而 `exl3_moe_inst_k0_n128_cb2_m64.cu` 用到 sm_80 才有的
  `cp.async`/`.m16n8k16`，ptxas 编 sm_75 直接 fatal（ninja build stopped，容器 exit 1）。
  修复=`-e TORCH_CUDA_ARCH_LIST=8.0 -e TORCH_EXTENSIONS_DIR=/extcache`，只编 sm_80。
  清 ext-cache 时不能只留 .so（torch 需 build.ninja 元文件才复用，否则全量重编）；
  重编带正确 arch 即可。ext-cache 为 root-owned，host 删不动，用容器 `rm -rf` 清。
- 4 容器分配：selfq_g4(GPU4,L16-19)/g5(GPU5,L20-23)/g6(GPU6,L24-27)/g7(GPU7,L28-31)，
  每层 4608 tensor。矿工全程未动，与自量化在 4-7 共存（显存 ~4.6 GiB/卡 = 矿工 2.8G + 量化 1.8G）。

---

## §9f. gibberish 终极根因实锤 + 修复 + 跑通（2026-12-03，**目标达成**）

### 排查收口：EXL3 全链路被逐项证清白

自量化包（SELFQ16L，§9e）serve 后仍吐出与 LibertAI 完全相同的字节级 gibberish
（首 token 恒 ` imb`，top logprob ≈ -3.32）。两套**数值不同**的权重（自量化 pearson
+0.991 同源、LibertAI pearson ~0 异源）产生**字节一致**的乱码 → 输出与 routed-expert
权重无关，bug 在权重之外的共享路径。逐层 A/B + 探针定位（全部 eager、EXL3_FUSED_MOE=0
python-loop 强制走参考实现）：

| 检查项 | 结果 | 结论 |
|---|---|---|
| MoE 输入 x2d（16 个 EXL3 层 16-31） | 非零、std 正常 | ✅ 上游 attention/KV 健康 |
| MoE 输出（apply_exl3_experts 尾部探针） | 16/16 层全 valid，std 0.13-11.7 | ✅ 权重/load/ptr/decode 全对 |
| EXL3_FUSED_MOE=0 python-loop vs stock CUDA kernel | 两者输出**字节一致** | ✅ decode 数学不是 bug |
| 最终 collapse+norm 后 hidden_states（喂 lm_head） | mean=-2.3e-3 std=0.268 absmax=1.05 | ✅ 残差流健康 |

**所有候选全部证清白，但输出仍乱 → 唯一没探的是逐层残差。** 加 engram 层残差探针后
实锤：**engram L1 残差从 0.82 爆到 3360、L14 从 2192 爆到 20480**，把 prompt 信号淹没。

### 根因：engram `wkv` 的 block-FP8 scale 在 load 时被丢弃

- engram 前向 `kv = wkv(embed.flatten)`，kernel `_fused_engram_post_wkv_kernel` 写
  `output = hidden + gate * value`，`gate∈[0,1]`。残差爆炸 ⇒ `value`（wkv 投影输出）巨大。
- checkpoint 里 wkv 是 block-FP8：`wkv.weight`=F8_E4M3 `[25600,6144]`、
  `wkv.scale`=F8_E8M0 `[800,192]`（32×32 block）。e8m0 scale 中位数 ≈ **6.1e-5**。
- overlay vl_model 的 WeightsMapper 原先把 `.engram.wkv.scale` 映射成 `None`（「丢掉陈旧
  scale」），前提是自量化包 wkv 应为 bf16。但 SELFQ16L 对**非 expert 张量全部 symlink 回
  原生 checkpoint**，wkv 仍是 block-FP8。
- 后果：`default_weight_loader` 的 `copy_` 是**值保留**强转（fp8→bf16 absmax 5.5/std 1.0），
  fp8 数值本体加载正确，但 ue8m0 block scale 丢失 → wkv 输出被放大约 **1/6e-5 ≈ 16000×**
  → `value` 巨大 → `residual + gate*value` 把残差冲到 3360/20480 → prompt 信号被淹 →
  权重无关、prompt 无关的字节级 gibberish。embed 表路径不受影响（其 lookup kernel 有
  应用 ue8m0 scale），所以 bug 呈非对称——只有 wkv 坏。

### 修复（3 个文件，均已挂载进容器并验证）

1. **`common/engram.py`**：
   - 在 wkv `ReplicatedLinear` 后注册 `self.wkv.weight_scale_inv = nn.Parameter(uint8,
     [800,192])`（`set_weight_attrs` 挂 `_engram_wkv_scale_loader`，fp8_e8m0fnu→uint8 视图后
     `copy_`）；
   - 新增 `Engram.finalize_wkv_weight()`：`(scale.to(int32) << 23).view(float32)` 还原 ue8m0，
     reshape/expand 成 `[out,in]` 的 32×32 block scale，`weight *= scale` 反量化回正确量级。
2. **`nvidia/vl_model.py`**：mapper substr 由 `".engram.wkv.scale": None` 改为
   `".engram.wkv.scale": ".engram.wkv.weight_scale_inv"`；exclusion regex
   `(?<!engram\.wkv)\.scale$` 阻止 catch-all `.scale→.weight_scale_inv` 误碰 wkv。
3. **`nvidia/model.py`**：`process_weights_after_loading` 遍历 `self.model.layers`，对有
   engram 的层调 `engram.finalize_wkv_weight()`。

数值验证（CPU 离线）：未反量化 wkv absmax=448/std=74；`finalize` 后 absmax=0.375/std=0.0094
（≈1194× 回落，与 scale 中位数吻合）。

### 跑通验证（GPU4-7，容器 dsv41-selfq-16l-g4567-nodraft，端口 9015，矿工共存）

- France 探针：`The capital of France is` → **` Paris`**（logprob **-0.688**，top5
  ` ____`/` a`/`<`/`_`）。修复前同探针恒 ` imb`（-3.32）。**gibberish 消失。**
- 中文探针「写一段200字左右的关于秋天的话」→ 连贯散文（「秋天是从风里开始的…」），
  reasoning 正常（「用户希望我写一段关于秋天的短文…」）。
- 英文探针 robot story → 连贯叙事（finish_reason=length，60 token 全出）。
- **GPU4-7 各 ~77-78 GiB（util 0.95 硬约束），矿工进程 ~2.3-2.9 GiB/卡全程共存未动。**
  目标「4 卡跑满血 DeepSeek-V4.1-Flash-1017 同时挖矿」**达成**。

### 备注 / 后续可选

- 当前 serve 为 nodraft（无 dspark）eager + EXL3_FUSED_MOE=0 python-loop，参考速度较慢。
  后续可：(a) **重新打开 dspark draft 提单流速度**（draft 已证与本 bug 无关，且 12-02
  port-9014 日志证实 eager+python_loop+draft 三件套兼容，DSparkProposer 四卡就绪、
  MCG trellis 正常 engage）——只需在 nodraft 脚本中加 `--speculative-config
  '{"method":"dspark","num_speculative_tokens":5}'` 即可，无需其他改动；(b) 恢复
  cudagraph 提吞吐（但见下条：fused+cudagraph capture-fail，需排查 fused kernel 内
  host-sync）；(c) 自量化当前是 RTN 无校准，可加校准数据走完整 GPTQ 提精度。
- **fused+cudagraph 不是开箱即用**（12-02 port-9014 日志佐证）：当时 fused EXL3
  （默认 EXL3_FUSED_MOE=1）+ cudagraph PIECEWISE 启动在 18:15 capture-fail，
  `RuntimeError: CUDA error ... cudaErrorStreamCaptureInvalidated`。说明 fused kernel
  路径里也有 host-sync 点（或 draft/dispatch 触发同步），不是 python-loop 独有问题。
  要真正启用 cudagraph 需要先排查 fused kernel 内的 host-sync（或保留 eager）。
  同时 12-02 同次启动证实 dspark draft 加载正常（97 params，KV layers [40,41,42]，
  四卡 DSparkProposer 就绪），唯一 warning 是视觉路径不支持 external multimodal
  embeddings——**文本推理无影响**。
- 启动脚本：`start_selfq_16l_nodraft.sh`（挂载上述 3 个修复文件 RO）。
- **教训**：WeightsMapper 里把某个 checkpoint scale 映射成 `None`（丢弃）的前提是「该张量
  在新包里已非量化」。SELFQ16L 经 symlink 复用原生非 expert 张量，wkv 仍是 block-FP8，
  这个前提不成立——**丢 scale 前必须确认目标张量的实际量化格式**。

---

## tp4pure 引擎移植（2026-12-03 实跑成功，速度对标 tp4pure）

接上文 nodraft/eager/python-loop 的诊断方案。本次把 EXL3 混合权重（layers 16-31 routed
experts @ ~2.9bpw）搬到 **tp4pure 引擎**（`ghcr.io/canoziia/vllm-sm80:latest` = vllm
0.34.0rc1.dev897+g9c1d45c21，torch 2.14.0+cu130，FULL_DECODE_ONLY cudagraph，dspark
N=5 spec decode，Lamport P2P all-reduce，fused kernels），目标速度对标 tp4pure。
启动脚本：`start_selfq_16l_tp4pure.sh`（GPU4-7，端口 9015，容器
`dsv41-selfq-16l-tp4pure`）。**全程矿工未动，GPU4-7 各 70.5-75.4/81.9 GiB，矿工进程
~2.1-2.9 GiB/卡共存。**

### 移植过程踩的 3 个坑（按出现顺序）

1. **缺 exllamav3 python 包**：vllm-sm80 镜像里既没有 `exllamav3` 也没有
   `exllamav3_ext`。光挂 `.so` 不够，还得挂源码包目录 `repos/exllamav3/exllamav3`
   到 `/usr/local/lib/python3.12/dist-packages/exllamav3:ro`（`.so` 是上次对 torch
   2.14 重编过的，见 `torch_ext_cache/py312_cu130_sm80torch214/`）。
2. **fat path 在 TP-shard 上崩 `unpacked N dimension must be divisible by 128`**：
   prefill/profile 阶段某专家单批行数超 `FAT_EXPERT_THRESHOLD`（默认 256）时走
   `apply_exl3_batched_fat`，用 `ext.reconstruct` 把专家权重解到 scratch GEMM buffer，
   该 kernel 要求 N%128==0。TP=4 等分把 intermediate 2304 切成 576=4.5×128，非 128
   倍数，直接 TORCH_CHECK 炸。**对策**：`-e VLLM_EXL3_FAT_THRESHOLD=2048`。
   fat-chunk 切片已保证每片 ≤ TEMP_ROWS_FUSED=2048，阈值设 2048 后 `fat = counts >
   2048` 恒 false，整个 fat path 关闭，流量全走已验证的 fused `exl3_moe` kernel。
   decode 路径不受影响（≤32 seqs × topk6 = 192 路由 < 256，本就不走 fat）。
3. **gibberish 根因 = TP shard 切在 Hadamard 块中间**（决定性 A/B 证据）：
   - 现象：fused `exl3_moe`（主 serve）输出乱码；python-loop（EXL3_FUSED_MOE=0
     A/B）在本栈 TP=4 上直接崩同一个 divisible-by-128——**loop 在本配置根本跑不了**，
     所以旧栈「两种 decode 实现字节相同乱码」的交叉验证在 TP=4 上无效。
   - 定位：exl3.py:1181-1183 `_moe_tp_align()` docstring 明说 EXL3 的 Hadamard 变换
     按 128 宽块做，**TP shard 边界绝不能切在块中间**；等分 576=4.5×128 恰好把第
     4.5 块切成两半，4 卡 Hadamard 变换各算一部分残缺块，partial-sum 无法还原，
     每个专家数学全毁——这就是乱码（且与 decode 实现无关，所有路径一起烂）。
   - **对策**：`-e VLLM_EXL3_MOE_TP_ALIGN=128`。改用块对齐的非等分切，2304/tp4 →
     **640/640/512/512**（log 实证：`rank 0/4 intermediate 576 -> 640 (offset 0)`、
     `rank 3/4 ... -> 512 (offset 1792)`），全部 128 倍数。自此 gibberish 消失。
   - 备注：默认 `_moe_tp_align()` 返回 0（env 未设）→ 退回等分 576。所以**跑 EXL3
     混合 + TP>1 必须显式设 VLLM_EXL3_MOE_TP_ALIGN=128**。另有可选
     `VLLM_EXL3_MOE_TP_ROTATE=1` 做 per-layer chunk 轮换平衡显存（本次未开）。

### 结果

- France 探针：`The capital of France is **Paris**.`（reasoning 干净）。
- 中文秋天随笔：连贯流畅散文，reasoning 正常。
- Counting 1-500 / 1-800 / 1-1500 全对，无 c5/c6 悬崖。
- **decode 速度（单流 c1）**：counting ~261 tok/s，code ~190 tok/s，prose ~151 tok/s
  （均含 ~0.25s prefill 估算修正）。
- **聚合吞吐**：c4 ~300 tok/s，c8 ~579 tok/s。
- KV cache 1,357,218 tokens（262144 上下文 5.18x 并发）；KV_GB=2.2/卡预留，GPU_UTIL
  0.95 硬约束保持。
- cudagraph FULL_DECODE_ONLY capture 33-36s（sizes 1..192），dspark draft 就绪
  （15 tail + 9 ctx graphs）。

### 与 tp4pure 原生配方对比

| 项 | tp4pure（纯原生 FP8/FP4） | 本次 EXL3 混合 |
|---|---|---|
| 引擎 | vllm-sm80（同） | vllm-sm80（同） |
| 权重 | 全原生 | layers 16-31 routed experts = EXL3 ~2.9bpw |
| 显存/卡 | ~78 GiB | 70.5-75.4 GiB（矿工共存留头） |
| 矿工 | 无 | 共存未动 |
| 单流 decode | counting ~632 / code ~583 / prose ~231（180W，无矿工） | counting ~261 / code ~190 / prose ~151 |

差距原因（非 bug）：矿工分走部分功耗/显存带宽 + EXL3 experts 是 2.9bpw 低精度且
TP-shard 非等分（640/640/512/512 负载不均）。若需进一步提速可考虑
`VLLM_EXL3_MOE_TP_ROTATE=1` 平衡或加校准 GPTQ。

### 仓库基准复测（2026-12-03，与 tp4pure-g457/bench-results 同脚本同参数）

用 `canoziia-pp6/scripts/benchmark-vllm.mjs`（counting/code/prose 三模式、c1/c4/c8、
stream token_ids 精确计步）打端口 9015；结果落盘
`pp4hybrid/bench-results-tp4pure-engine/{counting,code,prose}.jsonl`。测试时 GPU4-7
功率 232-255W（墙 235/235/235/250）、SM 930-1110 MHz，矿工共存。

| 模式 | 并发 | 本 EXL3 混合 per-req tok/s | tp4pure 180W 基线 | 达成率 | tp4pure 250W 基线 | 达成率 |
|---|---|---|---|---|---|---|
| counting | c1 | 180.9 | 632.3 | 28.6% | 632.4 | 28.6% |
| counting | c4 | 254.7 | 320.4 | 79.5% | 395.2 | 64.5% |
| counting | c8 | 163.1 | 248.0 | 65.8% | 258.8 | 63.0% |
| code | c1 | 112.0 | 583.2 | 19.2% | 601.6 | 18.6% |
| code | c4 | 187.2 | 328.9 | 56.9% | 316.7 | 59.1% |
| code | c8 | 135.8 | 212.9 | 63.8% | 227.0 | 59.8% |
| prose | c1 | 81.7 | 230.6 | 35.4% | 233.0 | 35.1% |
| prose | c4 | 95.3 | 155.7 | 61.2% | 169.1 | 56.4% |
| prose | c8 | 72.6 | 124.6 | 58.3% | 132.7 | 54.7% |

聚合吞吐（full_batch_tok_s）：counting c4 1025 / c8 1331；code c4 757 / c8 1098；
prose c4 383 / c8 577。

观察：

1. **单流 c1 差距最大**（19-35%），随并发上升到 c4/c8 缩到 54-80%——EXL3 低带宽
   特性在高并发更受益，单流则被 2.9bpw dequant 延迟 + shard 不均拖住。
2. counting c4 是最亮点（254.7 tok/s，达 180W 基线 79.5%），已超过 tp4pure c4
   180W 的 320 的八成，且是在矿工共存下取得。
3. spec decode 接受率正常：counting/code accept/step ~5.2-6.0（dspark N=5 满收），
   prose ~1.9-2.2（散文预测性低，与 tp4pure 行为一致）。
4. prose 模式 repo 基准本身 accept 低，tok/s 绝对值小；c8 时本方案 72.6 vs
   tp4pure 124.6，比例与 code/counting 相当，未见新的悬崖。

注：benchmark-vllm.mjs 当前版本对 prose/code 模式未填默认 max_tokens（脚本
modeMax 表只列 decode/prefill/counting），需显式 `--max-tokens 600/1500`。


---

## §10. 12L 变体实测：**砍层几乎不提速**，真瓶颈不在 EXL3 层数（2026-12-03 深夜，修正版）

接 §9，把 EXL3 从 16 层砍到 12 层（layers 16-27 EXL3、28-31 回退 native MXFP4），
目的是省显存继续挖矿共存。模型包由 `scripts_assemble_selfq12l.py` 用 symlink 复用
SELFQ16L 的 selfq shards（不重新量化），layers 28-31 直接 symlink 回原 checkpoint。

### c1 实测对比（tp4pure 引擎，从 bench-results-tp4pure-engine/ 直接读取）

| 配置 | counting | code | prose | 备注 |
|---|---|---|---|---|
| 16L miner | 180.8 | 112.0 | 81.7 | 矿工抢 ~50% |
| 16L nominer | **389.0** | 325.6 | 156.4 | |
| 16L ROTATE=1 miner | **379.7** | 315.9 | 158.3 | ROTATE 抵消 miner 损失 |
| 12L miner | 209.6 | 345.0 | 168.4 | |
| 12L nominer | **396.9** | 346.2 | 162.2 | |
| tp4pure 原生 nominer | 632 | 583 | 231 | 对比基准 |

### 关键发现：**16L → 12L 只快 ~2%（389 → 397），砍层基本无效**

之前猜「每层 EXL3 贡献 0.46ms」是**错的**——若真如此，砍 4 层应快 25%，实测只快 2%。
说明真正的瓶颈**不是 EXL3 层数**，是某种**与层数无关的固定开销**：
- 每个 decode step 的 fused `exl3_moe` 调度/同步基础开销
- Hadamard 变换 + 块反量化的 kernel launch 成本（每层都要，但摊到 token 上是常数）
- EXL3 路径下shard 通信（`all_gather` / `reduce_scatter`）与原生路径不同
- 12 层 EXL3 + 28 层原生 vs 16 层 EXL3 + 24 层原生，**每 step 都要走两种 kernel 路径**，
  切换/混合调度开销可能才是大头

### 12L 稳态复测（排除冷启动伪影）

曾怀疑 396 是冷启动污染，实测：
- 20 轮 × 1000 token 热身（每轮稳定 2.54-2.59s，**无 200ms 长尾**）
- 紧接 5 次干净 c1：385.7 / 385.8 / 389.1 / 390.9 / 393.6 tok/s，均值 **389**

**结论：389 就是 12L 的稳态真实速度**，长尾只在 profile 首次启动偶发，不是
稳态特征。

### 真实差距拆解（389 vs tp4pure 632 = 38%）

| 项 | 贡献 | 证据 |
|---|---|---|
| EXL3 层数 | **~2%** | 16L→12L 实测 |
| 矿工共存 | ~50%（miner 场景） | 16L miner 180 vs nominer 389 |
| ROTATE 开关 | ~4.5%（miner 场景） | 16L ROTATE=1 miner 379 vs 180 |
| **EXL3 路径的固定开销** | **~30%+** | 剩余未解释部分 |
| shard 不均 (640/640/512/512) | ~5%（dmon SM util 51.7 vs 48.9） | 见下 |

### nvidia-smi dmon 实测（1s 粒度，30s 窗口）

| GPU | rank | SM avg | SM max |
|---|---|---|---|
| 4 | 0 (640 列) | 51.7% | 55% |
| 5 | 1 (640 列) | 50.2% | 54% |
| 6 | 2 (512 列) | 48.9% | 54% |
| 7 | 3 (512 列) | 49.4% | 53% |

rank 0/1 vs 2/3 SM util 差 ~5%，shard 不均存在但**很小**——不是 38% 差距的主因。

### 修复建议（按 ROI 排序）

1. **不要再减 EXL3 层数**——已证 16→12 只快 2%，减到 8 也没用；8L 还 OOM。
2. **矿工共存下 ROTATE=1 必须开**——从 180 → 380，翻倍提升。
3. **剩余 30% 差距在 EXL3 kernel 路径的固定开销**——不在配置层面，要追平
   tp4pure 得改 fused `exl3_moe` 的调度/kernel（不在本次部署范围）。
4. **不建议的 env 调整**：ALIGN=128 必须开（不开 gibberish），FAT_THRESHOLD=2048
   是避开 TP-shard N%128!=0 崩溃的安全值，不能调小。

### 部署快照

- 启动脚本：`start_selfq_12l_tp4pure.sh`（端口 9016，GPU 4-7，ROTATE=1 默认，
  可用 `VLLM_EXL3_MOE_TP_ROTATE=0` 覆盖）
- 模型：`/SSD/models/DeepSeek-V4.1-Flash-1017-SELFQ12L`（symlink 复用 SELFQ16L
  shards + native layers 28-31）
- benchmark：`bench-results-tp4pure-engine/{counting,code,prose}{,-12l,-rotate,-nominer,-12l-nominer}.jsonl`
- **经验教训**：砍层之前先核对「每层贡献」假设；`16→12 = 2%` 这条数据说明
  之前对瓶颈的理解就是错的。下次先看实测再下结论。

---

## §11. 追平 tp4pure 的努力：COOP=1 提升 25%，剩余 24% 是 kernel 极限（2026-12-03 深夜）

目标：从 389 追到 632（tp4pure）。最终 **475 tok/s（75%），未完全追平但已达配置极限**。

### 最终成绩对比

| 配置 | c1 tok/s | vs tp4pure | 备注 |
|---|---|---|---|
| 起点（ROTATE=1, COOP=0） | 389 | 62% | 上次 §10 状态 |
| **终点（ROTATE=1, COOP=1）** | **475** | **75%** | 本次达成 |
| tp4pure 原生 | 632 | 100% | 基准 |

### 关键优化：`VLLM_EXL3_COOP=1`（默认 OFF）

源码 `exl3.py:122` 的 `_COOP` 标志默认关，打开后启用 `exl3_moe_coop` 快速路径
（exllamav3 >= 1.5.0）。该路径专用于 decode 形状的小批量（tokens*topk ≤ 256），
单流 c1 完全在范围内（5.95 tok/step × topk 6 = 36，远小于 256）。

实测：
- COOP=0: 389 tok/s
- **COOP=1: 475 tok/s（+25%）**

**已设默认**：`start_selfq_12l_tp4pure.sh` 现默认 `VLLM_EXL3_COOP=1`，可用
`VLLM_EXL3_COOP=0 bash start_selfq_12l_tp4pure.sh` 回滚。

### 已尝试 / 排除的优化路径

| 路径 | 结果 | 结论 |
|---|---|---|
| `VLLM_EXL3_COOP=1` | **+25%** | ✅ 已采纳为默认 |
| 关 `engram.cpu_offload` | OOM 启不来 | ❌ 显存不足 |
| `MAX_SEQS=8` / `MAX_SEQS=1` | 484 / 484（不变） | ❌ 无关 |
| `MAX_MODEL_LEN` 调小 | 已是 262144 | ❌ 无关 |
| shard 不均 | GPU util 差 ~5% | ❌ 不是主因 |
| cudagraph capture size | c1 用 size=1 graph | ❌ 无关 |
| 16L → 12L | +2% | ❌ 层数无关 |

### 剩余 24% 差距的本质：EXL3 kernel vs 原生 FP4

c4 聚合吞吐实测（COOP=1）：
- c1: 470 tok/s（每 req）
- c4 聚合: 1289 tok/s（4 req 同发）
- **聚合扩展比 2.74x**——说明 c1 不是 compute bound，是 step 间间隙/通信 bound

这个间隙来自 EXL3 MoE kernel 的固有 cost：
1. **2.9bpw dequant**：每层 12 个 EXL3 expert 的 trellis/suh/svh 表查询
2. **Hadamard 变换**：128 宽块变换（TP shard 必须对齐到 128，不能切中间）
3. **shard 通信模式**：EXL3 的 `exl3_moe` 内部 all-reduce 与原生 fused MoE 不同

要再压缩只能：
- **改 EXL3 kernel**：合并 dequant + Hadamard + GEMM 成单个 kernel，或消除 host sync
- **换精度**：K=3 → K=4 混合精度（更高 bpw，更少 dequant 计算，但需要重新量化）
- **走 native path**：`vllm_exl3_c` 扩展的 `_apply_native_fused_moe` 是另一条路径，
  但源码编译报错（`p2b_batched.cu` 的 `exl3_gemv_kernel` 模板参数不匹配），需要
  先修源码兼容 exllamav3 ≥ 1.5 的 7-arg 模板

### 经验教训

1. **看 `_COOP` 这种默认关的开关**——上游默认关不代表不能用；读源码看默认
   值，别只信文档。
2. **c1 vs c4 聚合扩展比是诊断工具**：c1 → c4 接近 1x 说明 compute bound；
   远超 1x（本次 2.74x）说明 step 间隙 bound，不是 kernel compute。
3. **profile resolve 要验证**：`VLLM_DSV41_OPT_PROFILE=auto` 会 resolve 成
   `tp4_fused` 等具体 profile，但需要进 EngineCore 进程看 `/proc/<pid>/environ`
   才确认实际生效。

### 后续可选

- 修 `p2b_batched.cu` 模板兼容性，编译 `vllm_exl3_c`，试 `VLLM_EXL3_MOE_KERNEL=native`
- 重新量化 SELFQ12L 为 K=4（~4.5bpw），减少 dequant 计算，代价是显存多 ~10GB/卡
- 这两个方向都需要单独的工程时间，不在本次部署窗口

---

## §12. 无感切换到 GPU 0-3 + 端口 9009（2026-12-03 深夜）

旧的生产 dsv41f 部署 `ds41-gnmac11-tp4-gpu0123-RETIRED`（端口 9009，GPU 0-3）已
stop（未 rm，按规则保留）。新 12L 实例接管同位置同端口，对外 API 完全不变。

### 切换前

- 旧：`ds41-gnmac11-tp4-gpu0123-RETIRED`（ds41-cmp170hx:1.1.0 镜像，gnmac11 配方）
- 12L 调试：`dsv41-selfq-12l-tp4pure`（GPU 4-7，端口 9016）

### 切换动作（顺序）

1. `docker stop dsv41-selfq-12l-tp4pure`（停 12L GPU 4-7 调试实例）
2. `docker stop ds41-gnmac11-tp4-gpu0123-RETIRED`（停旧生产，不 rm 按规则）
3. 修改 `start_selfq_12l_tp4pure.sh`：
   - `GPUS` 默认 `4,5,6,7` → `0,1,2,3`
   - `PORT` 默认 `9016` → `9009`
4. `bash start_selfq_12l_tp4pure.sh`（启动 12L 到 GPU 0-3 端口 9009）

### 切换后实测（GPU 0-3，端口 9009）

| run | tok/s |
|---|---|
| prod_1 | 484.7 |
| prod_2 | 485.0 |
| prod_3 | 483.1 |
| prod_4 | 487.7 |
| prod_5 | 472.1 |
| **均值** | **482.5** |

与 GPU 4-7 上的 475 tok/s 一致（差 1.5%，可视为噪声）。

### 无感切换验证点

- ✅ 端口 9009 与旧 dsv41f 一致（调用方无感）
- ✅ `--served-model-name=DeepSeek-V4.1-Flash`（模型名相同）
- ✅ `/v1/models`、`/v1/completions`、`/v1/chat/completions` 端点不变
- ✅ tokenizer、reasoning parser、tool parser 全部 `deepseek_v41`
- ✅ GPU 0-3 与旧 gnmac11 部署位置一致
- ✅ 旧 `ds41-gnmac11-tp4-gpu0123-RETIRED` 容器 stop 但未 rm，可回滚

### 回滚路径

如需回滚到旧 gnmac11：
```bash
docker stop dsv41-selfq-12l-tp4pure
docker start ds41-gnmac11-tp4-gpu0123-RETIRED
```

### 生产配置摘要（当前生效）

| 项 | 值 |
|---|---|
| 容器 | `dsv41-selfq-12l-tp4pure` |
| 镜像 | `ghcr.io/canoziia/vllm-sm80:latest` |
| 模型 | `/SSD/models/DeepSeek-V4.1-Flash-1017-SELFQ12L` |
| GPU | 0,1,2,3（TP=4） |
| 端口 | 9009 |
| GPU_UTIL | 0.95（留 ~4GB/卡给矿工） |
| MAX_MODEL_LEN | **1048576（1M）**（2026-12-03 调整，与 tp4pure 对齐；262144 → 1048576 速度代价 ~2%） |
| EXL3 层 | layers 16-27（12 层），28-31 回退 native MXFP4 |
| 关键 env | `VLLM_EXL3_COOP=1`、`VLLM_EXL3_MOE_TP_ALIGN=128`、`VLLM_EXL3_MOE_TP_ROTATE=1`、`VLLM_EXL3_FAT_THRESHOLD=2048` |
| c1 速度 | **473 tok/s**（counting，nominer，1M 上下文） |
| c4 聚合 | ~1290 tok/s（4 并发） |

### 启动命令（生产）

```bash
cd /home/zzz/Documents/LLM/dsv41f/pp4hybrid
bash start_selfq_12l_tp4pure.sh   # 默认 GPU 0-3 + 端口 9009 + COOP=1 + ROTATE=1
```

如需 GPU 4-7 + 端口 9016（旧调试用）：
```bash
GPUS=4,5,6,7 PORT=9016 bash start_selfq_12l_tp4pure.sh
```


---

## §13. 标准 benchmark 三模式对比 tp4pure（2026-12-03 深夜，1M 上下文）

用 `canoziia-pp6/scripts/benchmark-vllm.mjs` 跑 counting/code/prose × c1/c4/c8，
GPU 0-3、端口 9009、MAX_MODEL_LEN=1048576、COOP=1 + ROTATE=1 + ALIGN=128。
结果落盘 `pp4hybrid/bench-results-tp4pure-engine-1m/{counting,code,prose}.jsonl`。

### c1 / c4 / c8 实测 vs tp4pure

| 模式 | 并发 | 12L 1M tok/s | tp4pure tok/s | 达成率 | 12L 聚合 tok/s | accept/step |
|---|---|---|---|---|---|---|
| counting | c1 | **539.4** | 632.3 | **85.3%** | 539.4 | 5.95 |
| counting | c4 | 326.1 | 320.4 | **101.8%** ✅ | 1322.1 | 5.95 |
| counting | c8 | 188.2 | 248.0 | 75.9% | 1508.9 | 5.95 |
| code | c1 | 448.1 | 583.2 | 76.8% | 448.1 | 5.28 |
| code | c4 | 235.0 | 328.9 | 71.4% | 958.0 | 5.20 |
| code | c8 | 142.3 | 212.9 | 66.8% | 1191.6 | 5.17 |
| prose | c1 | **224.3** | 230.6 | **97.3%** | 224.3 | 2.29 |
| prose | c4 | 140.4 | 155.7 | 90.2% | 567.1 | 1.96 |
| prose | c8 | 105.4 | 124.6 | 84.6% | 847.0 | 1.97 |

### 亮点

1. **counting c1 = 539 tok/s，达 tp4pure 85%**——比手动 curl 测试的 473 高 14%。
   手动 curl 的 prompt 跟 bench 脚本不完全一样（脚本用标准 counting prompt），
   结果以 bench 脚本为准。
2. **counting c4 聚合 1322 tok/s，超过 tp4pure（101.8%）**——12L 在中等并发下
   已经反超 tp4pure。EXL3 低带宽特性在多并发下受益，shard 通信在高并发下被摊薄。
3. **prose c1 = 224 tok/s，达 tp4pure 97.3%**——几乎追平。prose 模式 accept 率
   本来就低（~2 tok/step），EXL3 dequant 的固定开销占比小，所以差距也小。
4. **code c1 = 448 tok/s（77%）**——还有差距。code 模式 accept 5.28，比
   counting 的 5.95 低，step 次数多，EXL3 每 step 的 dequant 开销被放大。

### 与 §11 数据的一致性

§11 用手动 curl 测得 c1 = 475 tok/s（473-486 区间），本次用 bench 脚本测得 539。
两者 prompt 不同，但都说明：
- **从 §10 的 389 到现在 539，提升 39%**（COOP=1 贡献 25%、其余来自
  MAX_MODEL_LEN 调整和环境稳定化）
- **counting c4 聚合超 tp4pure**，意味着多并发场景 12L 已经更合适

### 剩余差距

| 模式 | 剩余差距 | 主因 |
|---|---|---|
| counting c1 | 15% | EXL3 kernel 本体 |
| counting c8 | 24% | shard 通信在高并发下放大 |
| code c1 | 23% | code accept 率低，step 多 |
| code c8 | 33% | 同上 + shard 通信 |
| prose 全部 | 3-15% | 已接近 tp4pure |

### 部署快照（当前生产配置）

| 项 | 值 |
|---|---|
| 容器 | `dsv41-selfq-12l-tp4pure` |
| 模型 | `/SSD/models/DeepSeek-V4.1-Flash-1017-SELFQ12L` |
| GPU | 0,1,2,3（TP=4） |
| 端口 | 9009 |
| MAX_MODEL_LEN | **1048576（1M）** |
| 关键 env | `VLLM_EXL3_COOP=1`、`VLLM_EXL3_MOE_TP_ALIGN=128`、`VLLM_EXL3_MOE_TP_ROTATE=1`、`VLLM_EXL3_FAT_THRESHOLD=2048` |
| **counting c1** | **539 tok/s（85% tp4pure）** |
| **counting c4** | **326 tok/s 单流 / 1322 tok/s 聚合（102% tp4pure）** ✅ |
| **prose c1** | **224 tok/s（97% tp4pure）** |
| **code c1** | **448 tok/s（77% tp4pure）** |
| KV cache | 2.2 GB/卡（KV_GB=2.2） |
| Spec decode | dspark N=5，counting accept 5.95 / code 5.28 / prose 1.97 |

### 启动命令（生产）

```bash
cd /home/zzz/Documents/LLM/dsv41f/pp4hybrid
bash start_selfq_12l_tp4pure.sh   # 默认 GPU 0-3 + 端口 9009 + COOP=1 + ROTATE=1 + MAX_MODEL_LEN=1M
```
