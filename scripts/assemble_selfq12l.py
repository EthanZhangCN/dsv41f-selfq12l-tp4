#!/usr/bin/env python3
"""Assemble SELFQ12L package: EXL3 routed experts on layers 16-27 (12 layers),
layers 28-31 fall back to native MXFP4. Reuses the already-generated selfq
shards from SELFQ16L (K=3 for 16/17/23-27, K=2 for 18-22), so NO requant is
needed -- only symlinks, merged index, config.json and quantization_config.json
are rebuilt. Layers 28-31 resolve to native via symlinks into DeepSeek-V4.1-Flash-1017.

Usage:
    MODELS_DIR=/path/to/models python3 assemble_selfq12l.py

Expects under MODELS_DIR:
    DeepSeek-V4.1-Flash-1017/                  (native base)
    DeepSeek-V4.1-Flash-1017-SELFQ16L/         (selfq shards source)
    DeepSeek-V4.1-Flash-1017-SELHYB-16L/       (config template)

Produces:
    DeepSeek-V4.1-Flash-1017-SELFQ12L/         (output, ~49.6 GB symlinked)

Speed motive: drop 4 K=3 EXL3 layers (28-31) to cut decode-step cost while
keeping miner co-residency (12L VRAM headroom ~4.5 GiB/rank).
"""
import json, os, re, sys, shutil

MODELS_DIR = os.environ.get("MODELS_DIR", "/models")
NAT = os.path.join(MODELS_DIR, "DeepSeek-V4.1-Flash-1017")
SRC16 = os.path.join(MODELS_DIR, "DeepSeek-V4.1-Flash-1017-SELFQ16L")
OUT = os.path.join(MODELS_DIR, "DeepSeek-V4.1-Flash-1017-SELFQ12L")
SEL = os.path.join(MODELS_DIR, "DeepSeek-V4.1-Flash-1017-SELHYB-16L")

EXL3_LAYERS = list(range(16, 28))          # 12 layers: 16..27
K2_LAYERS = {18, 19, 20, 21, 22}           # keep 16L footprint (K=2 shards exist)
NATIVE_LAYERS = [n for n in range(40) if n not in EXL3_LAYERS]

EXL3_KEY_RE = re.compile(
    r'layers\.(\d+)\.ffn\.experts\.(\d+)\.w[123]\.(suh|svh|mul1|trellis)$')
NATIVE_ROUTED_RE = re.compile(
    r'layers\.(\d+)\.ffn\.experts\.\d+\.w[123]\.(weight|scale)$')


def read_hdr(path):
    import struct
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def main():
    os.makedirs(OUT, exist_ok=True)

    # ---- 0) collect the 12 layers' selfq shards from SELFQ16L ----
    selfq_index = {}
    for L in EXL3_LAYERS:
        fname = f"selfq_L{L}_k2.safetensors" if L in K2_LAYERS else f"selfq_L{L}.safetensors"
        sp = os.path.join(SRC16, fname)
        if not os.path.exists(sp):
            print(f"MISSING {sp} -- SELFQ16L shards required"); sys.exit(2)
        # link (not copy) the shard into OUT so we do not duplicate ~4.4 GiB/layer.
        # Use a RELATIVE symlink so it stays valid inside the container's /models mount.
        dst = os.path.join(OUT, fname)
        if not os.path.exists(dst):
            os.symlink(os.path.relpath(sp, OUT), dst)
        hdr = read_hdr(sp)
        for k in hdr:
            if k == "__metadata__":
                continue
            m = EXL3_KEY_RE.match(k)
            if not m:
                print(f"unexpected key in {sp}: {k}"); sys.exit(2)
            selfq_index[k] = fname
    print(f"selfq EXL3 keys: {len(selfq_index)} "
          f"(expect {len(EXL3_LAYERS)}*384*3*4={len(EXL3_LAYERS)*384*3*4})")

    # ---- 1) native keys: keep all EXCEPT the 12 layers' routed experts ----
    nat_idx = json.load(open(os.path.join(NAT, "model.safetensors.index.json")))["weight_map"]
    exl3_set = set(EXL3_LAYERS)
    keep_native = {}
    for k, shard in nat_idx.items():
        m = NATIVE_ROUTED_RE.match(k)
        if m and int(m.group(1)) in exl3_set:
            continue                      # replaced by EXL3
        keep_native[k] = shard
    print(f"native keep={len(keep_native)} (dropped {len(nat_idx)-len(keep_native)} routed)")

    # ---- 2) symlink native shards ----
    linked = set()
    for k, shard in keep_native.items():
        if shard in linked:
            continue
        dst = os.path.join(OUT, shard)
        if not os.path.exists(dst):
            # relative symlink so it resolves under the container's /models mount
            os.symlink(os.path.relpath(os.path.join(NAT, shard), OUT), dst)
        linked.add(shard)
    print(f"symlinked {len(linked)} native shards")

    # ---- 3) merged index ----
    new_index = dict(keep_native)
    new_index.update(selfq_index)
    with open(os.path.join(OUT, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": new_index}, f, indent=2)
    print(f"merged index: {len(new_index)} keys")

    # ---- 4) quantization_config.json (K=3 base + layer_bits 18-22:2, EXL3=16-27) ----
    sel_cfg = json.load(open(os.path.join(SEL, "config.json")))
    qc = dict(json.load(open(os.path.join(SEL, "quantization_config.json"))))
    qc["source_layers"] = NATIVE_LAYERS
    qc["bits"] = 3
    qc["layer_bits"] = {str(L): 2 for L in sorted(K2_LAYERS)}
    qc["codebook"] = "mul1"
    qc["scope"] = "dsv41_main_routed_experts_only_selfq"
    with open(os.path.join(OUT, "quantization_config.json"), "w") as f:
        json.dump(qc, f, indent=2)
    print(f"quantization_config.json: source_layers={len(NATIVE_LAYERS)}, "
          f"bits=3, layer_bits={qc['layer_bits']}")

    # ---- 5) config.json (SELHYB minus embedded qc) ----
    cfg = dict(sel_cfg)
    cfg.pop("quantization_config", None)
    with open(os.path.join(OUT, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print("config.json written")

    # ---- 6) aux files from native ----
    aux = []
    for name in os.listdir(NAT):
        if name.endswith(".safetensors") or name == "model.safetensors.index.json":
            continue
        src = os.path.join(NAT, name)
        dst = os.path.join(OUT, name)
        if name == "config.json":
            continue
        if os.path.isdir(src):
            if not os.path.exists(dst):
                os.symlink(os.path.relpath(src, OUT), dst)
            aux.append(name + "/")
        elif not os.path.exists(dst):
            try:
                os.symlink(os.path.relpath(src, OUT), dst)
            except OSError:
                shutil.copyfile(src, dst)
            aux.append(name)
    print("aux files:", sorted(aux))
    print("SELFQ12L-ASSEMBLED", OUT)


if __name__ == "__main__":
    main()
