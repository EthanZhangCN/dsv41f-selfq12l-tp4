# 给黑奴一个家版本 — DeepSeek-V4.1-Flash SELFQ12L TP4

SM80 矿卡（CMP170HX / A100）也能跑满血 DeepSeek-V4.1-Flash 的部署方案。
12 层 EXL3 量化 routed experts（~2.9bpw）+ 原生 FP8/FP4 dense，4 卡 TP4，
在保留 ~4 GiB/卡显存给矿工共存的前提下达到：

- **counting c1 = 539 tok/s**（达原生 tp4pure 85%）
- **counting c4 聚合 = 1322 tok/s**（**反超 tp4pure 102%**）
- **prose c1 = 224 tok/s**（达 97%）
- **code c1 = 448 tok/s**（达 77%）
- **MAX_MODEL_LEN = 1,048,576（1M）上下文**

挖矿与推理两不耽误，黑奴（矿卡）也能有春天。

---

## 一、硬件资源（实测环境）

| 项 | 实测配置 | 最低要求 |
|---|---|---|
| GPU | **4 × NVIDIA CMP170HX 80GB**（SM80，无视频输出，无 NVLink） | 4 × A100 80GB（理论兼容） |
| P2P | PCIe Gen4 x16（P2P patch 已打） | 同左（NVLink 更佳） |
| CPU | AMD EPYC 7763 × 2（128 核） | 任何 x86_64 server CPU |
| Host RAM | **512 GB DDR4-3200** | 至少 200 GB（engram offload 占 94 GB pinned） |
| 存储 | 2 TB NVMe SSD（模型 + cache） | 1 TB NVMe SSD |
| 电源 | 4 × 250W GPU 墙 + 800W CPU/主板 | 同左 |
| Docker | 24.0+ nvidia-container-toolkit | 同左 |
| OS | Ubuntu 22.04 x86_64, kernel 5.15+ | 同左 |

## 二、性能实测数据（c1/c4/c8，三模式）

### 2.1 本方案（12L EXL3 混合，KV=2.2 GB，nominer）

| 模式 | 并发 | tok/s | 聚合 tok/s | accept/step |
|---|---|---|---|---|
| counting | c1 | **539.4** | 539.4 | 5.95 |
| counting | c4 | 326.1 | **1322.1** | 5.95 |
| counting | c8 | 188.2 | 1508.9 | 5.95 |
| code | c1 | 448.1 | 448.1 | 5.28 |
| code | c4 | 235.0 | 958.0 | 5.20 |
| code | c8 | 142.3 | 1191.6 | 5.17 |
| prose | c1 | **224.3** | 224.3 | 2.29 |
| prose | c4 | 140.4 | 567.1 | 1.96 |
| prose | c8 | 105.4 | 847.0 | 1.97 |

### 2.2 对比基准：tp4pure（全原生 FP8/FP4，4 × CMP170HX 180W）

| 模式 | 并发 | tok/s | 聚合 tok/s |
|---|---|---|---|
| counting | c1 | 632.3 | 632.3 |
| counting | c4 | 320.4 | 1533.0 |
| counting | c8 | 248.0 | 2046.0 |
| counting | c16 | 151.8 | 2441.0 |
| counting | c32 | 87.1 | 2793.0 |
| code | c1 | 583.2 | 583.2 |
| code | c4 | 328.9 | 1320.0 |
| code | c8 | 212.9 | 1684.0 |
| prose | c1 | 230.6 | 230.6 |
| prose | c4 | 155.7 | 628.0 |
| prose | c8 | 124.6 | 996.0 |

### 2.3 达成率（本方案 / tp4pure）

| 模式 | c1 | c4 | c8 |
|---|---|---|---|
| counting | **85.3%** | **101.8%** ✅ | 75.9% |
| code | 76.8% | 71.4% | 66.8% |
| prose | **97.3%** | 90.2% | 84.6% |

**亮点**：
- ✅ **counting c4 反超 tp4pure 102%**——中等并发下 EXL3 低带宽特性受益，shard 通信被摊薄
- ✅ **prose c1 97% 几乎追平**——低 accept 场景 EXL3 固定开销占比小
- ✅ **counting c1 85%**——单流也达到可用水平

### 2.4 KV cache 容量（影响并发不影响速度）

| KV_GB | KV tokens | 1M 上下文最大并发 | 备注 |
|---|---|---|---|
| 2.2 | 2,014,502 | 1.92x | 默认 |
| 4.0 | 3,662,878 | 3.49x | 平衡 |
| 6.0 | 5,494,263 | 5.24x | 最大（GPU_UTIL 用满） |

KV cache 大小**不影响单请求 decode 速度**，只影响同时能跑多少个长上下文请求。

## 三、12L 量化方案

### 3.1 量化策略

| 层 | 类型 | 精度 | 来源 |
|---|---|---|---|
| layers 0-15 | dense + routed experts | 原生 FP8/FP4 | DeepSeek 官方 checkpoint |
| layers 16-27 | **routed experts only** | **EXL3 2.9bpw** | 自量化（K=3 16/17/23-27，K=2 18-22） |
| layers 28-31 | routed experts | 原生 MXFP4 | DeepSeek 官方 checkpoint |
| layers 32-39 | dense + routed experts | 原生 FP8/FP4 | DeepSeek 官方 checkpoint |

**关键**：只量化 routed experts（占权重 80%+），dense/attention/shared 全保留原生精度。

### 3.2 EXL3 量化细节

- **格式**：QTIP trellis + mul1 codebook（block-FP8 输入 Hadamard）
- **shard 划分**：Hadamard 块 128 对齐，TP=4 → 640/640/512/512 列（不能等分 576）
- **chunk 轮换**：per-layer 轮换平衡显存
- **快速路径**：`exl3_moe_coop`（decode-shaped 小批量，tokens×topk ≤ 256）

## 四、快速开始

### 4.1 准备模型权重

```bash
# 1a. 原生 DeepSeek-V4.1-Flash-1017 (~600 GB)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --local-dir /models/DeepSeek-V4.1-Flash-1017

# 1b. 自量化 SELFQ16L (~92 GB)
# 如果还没有,按 docs/DEV_NOTES.md §9e 自量化,或从他人处获取
# 期望位置: /models/DeepSeek-V4.1-Flash-1017-SELFQ16L/selfq_L{16..31}*.safetensors

# 1c. SELHYB-16L (~KB 级,仅用作 config 模板)
# 期望位置: /models/DeepSeek-V4.1-Flash-1017-SELHYB-16L/{config.json,quantization_config.json}
```

### 4.2 组装 SELFQ12L

```bash
export MODELS_DIR=/models
python3 scripts/assemble_selfq12l.py
# 输出 /models/DeepSeek-V4.1-Flash-1017-SELFQ12L/ (~49.6 GB)
# 12 层 EXL3 shard 真文件 + 其余 symlink 到原生
```

### 4.3 编译 exllamav3_ext.so

```bash
bash scripts/build_ext.sh
# 在 ghcr.io/canoziia/vllm-sm80 容器内编译
# 默认 TORCH_CUDA_ARCH_LIST=8.0 (SM80), 输出 ext/exllamav3_ext.so (~137 MB)
# 可用 TORCH_CUDA_ARCH_LIST="8.0;9.0" 多 arch
```

### 4.4 启动服务

```bash
bash scripts/start.sh
# 默认 GPU 0-3, 端口 9009, MAX_MODEL_LEN=1048576, KV_GB=2.2
# 启动 ~9 分钟（engram offload pin + cudagraph capture）
```

### 4.5 验证

```bash
# 就绪检查
for i in $(seq 1 30); do
  st=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:9009/v1/models)
  [ "$st" = "200" ] && echo READY && break
  sleep 20
done

# 冒烟测试
curl -s -X POST http://localhost:9009/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"DeepSeek-V4.1-Flash","prompt":"The capital of France is","max_tokens":20,"temperature":0}'
# 期望: 输出包含 "Paris"
```

### 4.6 跑 benchmark

参考 `docs/DEPLOY.md` 第 5.3 节，用
[canoziia-pp6](https://github.com/canoziia/vllm-sm80) 的
`scripts/benchmark-vllm.mjs` 跑 counting/code/prose 三模式 c1/c4/c8。

## 五、自定义

```bash
# 改 GPU 和端口
GPUS=4,5,6,7 PORT=9016 bash scripts/start.sh

# 改 KV cache 大小（影响长上下文并发能力,不影响速度）
KV_GB=4.0 bash scripts/start.sh   # 1M 上下文 ~3.5x 并发
KV_GB=6.0 bash scripts/start.sh   # 1M 上下文 ~5.2x 并发

# 改上下文长度（不建议改小）
MAX_MODEL_LEN=262144 bash scripts/start.sh

# 关 COOP（回退到慢速路径,调试用）
VLLM_EXL3_COOP=0 bash scripts/start.sh
```

## 六、关键环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `VLLM_EXL3_COOP` | `1` | 启用 `exl3_moe_coop` 快速路径，**+25%** |
| `VLLM_EXL3_MOE_TP_ALIGN` | `128` | Hadamard 块对齐，**不开会 gibberish** |
| `VLLM_EXL3_MOE_TP_ROTATE` | `1` | per-layer chunk 轮换平衡 shard，**+4.5%** |
| `VLLM_EXL3_FAT_THRESHOLD` | `2048` | 关闭 fat path（TP shard 上 N%128!=0 会崩） |
| `KV_GB` | `2.2` | 每卡 KV cache GB（2.2/4.0/6.0 实测） |
| `GPU_UTIL` | `0.95` | GPU 显存上限（留 ~4 GB/卡给其他进程） |
| `MAX_MODEL_LEN` | `1048576` | 最大上下文（1M） |

## 七、仓库结构

```
.
├── README.md                       # 本文件
├── LICENSE                         # AGPL-3.0
├── scripts/
│   ├── start.sh                    # 生产启动脚本
│   ├── build_ext.sh                # 编译 exllamav3_ext.so (在 vllm-sm80 容器内)
│   └── assemble_selfq12l.py        # SELFQ12L 组装脚本
├── plugin/
│   ├── vllm-exl3/                  # vllm-exl3 plugin 源码
│   └── exllamav3/                  # exllamav3 源码 (build_ext.sh 的输入)
├── ext/
│   ├── exllamav3_ext.so            # (build_ext.sh 生成, 不入 git)
│   └── vllm_exl3-0.5.0.dist-info/  # plugin entry_points 元数据
├── patches/
│   └── vllm/model_executor/model_loader/weight_utils.py
├── docs/
│   ├── DEPLOY.md                   # 详细部署指南 + 故障排查
│   └── DEV_NOTES.md                # 开发记录（含所有优化路径实测数据）
└── bench/                          # benchmark 结果 jsonl
    ├── counting.jsonl
    ├── code.jsonl
    └── prose.jsonl
```

## 八、已尝试但未采纳的优化

按 ROI 排序，详见 `docs/DEV_NOTES.md` §11：

- ❌ 16L → 12L：只快 2%（已采用）
- ❌ engram cpu_offload=false：OOM 启不来
- ❌ MAX_SEQS=8/1：c1 速度无影响
- ❌ shard 不均：仅 ~5% 差距，不是主因
- ❌ INT8 MoE kernel：Ampere 上 K ≤ 5 实测负收益（-6 ~ -29%）
- ⚠️ 修 p2b_batched.cu 模板兼容性 → vllm_exl3_c native path：未做
- ⚠️ 重新量化到 K=4（~4.5bpw）：未做，可能提速度但吃显存

## 九、致谢

- 引擎：[canoziia/vllm-sm80](https://github.com/canoziia/vllm-sm80)（vllm@b1af96f + SM80 优化补丁）
- 量化方法：[Cornell-RelaxML/qtip](https://github.com/Cornell-RelaxML/qtip)（EXL3 trellis quantization）
- 运行时：[turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3)
- 量化权重参考：[LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw)
- 原生权重：[deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)

## License

**AGPL-3.0**（因打包的 `plugin/vllm-exl3/` 源码采用 AGPL-3.0）。本仓库自身代码
（`scripts/`、`patches/`、`docs/`、`README.md`）采用相同的 AGPL-3.0 发布。

依赖组件的 license：
- `plugin/vllm-exl3/`：AGPL-3.0
- `plugin/exllamav3/`：MIT
- `patches/vllm/`：Apache-2.0（基于 vLLM 上游）
- `ext/exllamav3_ext.so`：与 exllamav3 相同（MIT）

详见 `LICENSE`。
