# inklingd (`inkd`)

Native Blackwell (`sm_120a`) C++/CUDA inference engine for [`Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw`](https://huggingface.co/Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw) (48-layer MoE, 384 routed experts/layer, top-8).

**Highlights:**
- **MXFP8 dense linear backbone + NVFP4 Block-8 lossless MTP speculative decoding** — 100% bit-exact greedy parity (`KL = 2.51e-14` vs. BF16 reference)
- **Dual-DMA EXL3 expert engine** — pins hot EXL3 2/3/4-bit MCG experts in VRAM (~79–80 GiB on a 96 GB card) and streams cold experts from pinned host RAM overlapped with compute
- **CUDA Graphs** — captures 48-layer decode micro-ops and the Markov MTP draft head to eliminate launch overhead
- **Zero-re-download setup** — point directly at an already-downloaded `Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw` directory
- **Built-in Gate-2 8-Layer DSA & FP8 Global KV** — optional sparse attention + FP8 KV flags for `64K–256K+` long-context serving

---

## Quickstart

### 1. Already Have `Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw` Downloaded (Zero Re-Download)

Point `setup.sh` straight at your existing checkpoint directory. It validates all 74 required safetensors/tokenizer files without downloading anything, compiles `build/inkd_bench` for `sm_120a`, auto-tunes `--pinned-ram-gib` for your host RAM, and saves `.inkd.env`:

```bash
git clone https://github.com/t4lus-sec/inklingd.git
cd inklingd

./setup.sh --model-dir /path/to/Inkling-2-Small-EXL3-2.55bpw

# Optional (recommended for text tokenization in --prompt / --calibrate):
pip install tokenizers jinja2

# Run text generation (MXFP8 dense + NVFP4 Block-8 lossless MTP by default):
./run.sh --prompt "Write a lock-free ring buffer in C++20 and explain its memory ordering."
```

You can also bypass `.inkd.env` at any time using `INKD_MODEL_DIR` or `--model`:

```bash
INKD_MODEL_DIR=/path/to/Inkling-2-Small-EXL3-2.55bpw ./run.sh --prompt "Hello!"
# or directly on the compiled binary:
./build/inkd_bench --model /path/to/Inkling-2-Small-EXL3-2.55bpw --dense-fmt mxfp8 --mtp 1 --mtp-fmt nvfp4 --parity-check
```

### 2. Fresh Checkpoint Download

If you have not downloaded the ~205 GB EXL3 checkpoint yet, pass `--download`:

```bash
pip install -U huggingface_hub tokenizers jinja2
./setup.sh --download ./models/Inkling-2-Small-EXL3-2.55bpw
./run.sh --prompt "Explain Blackwell MXFP8 tensor cores in 3 bullets."
```

### 3. Hot-Map Calibration & Benchmarking

Calibrating a hot-expert map once (~2,048 multi-domain tokens) places the most frequently routed EXL3 experts in VRAM for maximum cache hit rate:

```bash
# Generates ./hot_map.txt (automatically picked up by subsequent ./run.sh calls)
./run.sh --calibrate

# Run RAW vs MTP bit-exact parity check + decode and 1K/4K/16K prefill benchmark suite
./run.sh --bench
```

---

## Verified Single-GPU Benchmarks (RTX PRO 6000 Blackwell, `sm_120a`)

Measured on a single 96 GB RTX PRO 6000 Blackwell workstation GPU against `Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw`:

| Workload | Configuration | Throughput / Result |
| --- | --- | --- |
| **Raw decode** | `MXFP8` dense, no MTP | `~50.0 tok/s` |
| **Lossless Block-8 MTP decode** | `MXFP8` dense + `NVFP4` MTP (`depth=7`, 100% bit-exact greedy parity) | **`131.23 tok/s`** (`5.10` avg accepted tok/step, `38.32 ms/step`, `KL = 2.51e-14` vs. exact BF16) |
| **Real 16K codebase prefill** | `chunk=8192`, `79.2 GiB` VRAM experts | **`5,358 tok/s`** |
| **Real 16K codebase prefill (max chunk)** | `chunk=16384` | **`6,419 tok/s`** (`2.55 s` total) |

### Memory Footprint

- **VRAM:** `~14.8 GiB` non-expert dense backbone + KV + workspace, leaving `~79–80 GiB` for hot EXL3 experts on a 96 GB GPU (`--vram-expert-gib`, auto-capped to available free VRAM).
- **Host RAM:** `~95 GiB` total for cold EXL3 experts + pinned host embeddings. Use `--pinned-ram-gib` to bound pinned memory on 122–128 GiB workstations (`./setup.sh` automatically leaves >=45 GiB OS headroom on <=128 GiB systems, or allocates `140 GiB` on 176+ GiB servers).

---

## Long-Context Gate-2 DSA & FP8 Global KV (`64K–256K+`)

Inkling-2-Small alternates 5 sliding-window local layers with 1 global attention layer (8 global layers total). `inklingd` ships native Blackwell kernels for long-context serving:

- **Gate-2 8-Layer DSA (`--dsa-weights <PATH> --dsa-topk 2048`):** Runs a GQA-8 `r=32` Lightning Indexer on all 8 global layers, always preserving the exact `W_SINK=64` initial sink tokens and `W_LOCAL=1024` local window alongside the top-`K` far keys per KV head.
- **FP8 Global KV Cache (`--kv-fp8 1`):** Quantizes global-layer K/V cache storage to FP8 E4M3 (`~4.06 GiB` at 256K context vs. `8.0 GiB` in BF16).

Example invocation:

```bash
./run.sh --prompt "Summarize the architecture." \
  --max-context 131072 \
  --dsa-weights /path/to/dsa_indexer.bin \
  --dsa-topk 2048 \
  --kv-fp8 1
```

Build and run the standalone CPU-vs-GPU unit test for all 7 Blackwell DSA + FP8 Global KV kernels:

```bash
make test
./build/test_dsa_kernels
```

---

## Build Options & Repository Layout

Build manually with `make` (override `CUDA_ARCH` or `NVCC` as needed):

```bash
make -j all          # builds build/inkd_bench (default: CUDA_ARCH=sm_120a)
make -j test         # builds build/test_dsa_kernels
make clean
```

```text
inklingd/
├── Makefile                # Parallel-safe build for build/inkd_bench & build/test_dsa_kernels
├── setup.sh                # Checkpoint validator, optional HF downloader, host RAM auto-tuner, builder
├── run.sh                  # Plug-and-play CLI (--prompt, --bench, --calibrate, raw flag passthrough)
├── src/
│   ├── main.cpp            # CLI entry point, parity check, prefill/decode benchmark harness
│   ├── inkling_engine.*    # 48-layer engine, MXFP8/NVFP4 linear dispatch, CUDA Graphs, Block-8 MTP
│   ├── expert_store.hpp    # Dual-DMA VRAM + pinned host RAM EXL3 expert cache & hot-map loader
│   ├── safetensors.hpp     # Zero-copy mmap safetensors reader
│   ├── inkd_kernels.cuh    # Blackwell MXFP8, NVFP4, NF12, short-conv, and fusion CUDA kernels
│   ├── inkd_dsa.cuh        # Gate-2 8-layer DSA Lightning Indexer & FP8 global KV CUDA kernels
│   ├── tf_launchers.hpp    # Host launcher interface to TensorFold/EXL3 kernel wrappers
│   ├── wrap_*.cu           # Thin CUDA compilation units for attention, ops, DSpark MTP, EXL3
│   └── test_dsa_kernels.cu # CPU-vs-GPU unit test for all 7 DSA + FP8 KV kernels
├── kernels/                # Minimal EXL3 & Inkling-2/DSpark CUDA kernel closure
└── scripts/
    ├── inkd_tok.py         # Chat-template tokenizer + float32 logit KL verifier
    └── inkd_cal.py         # Diverse 2,048-token multi-domain hot-map calibration generator
```

### Requirements

- **GPU:** NVIDIA Blackwell (`sm_120a`, e.g., RTX PRO 6000 Blackwell 96 GB)
- **Software:** Linux x86_64, CUDA Toolkit with `sm_120a` support (12.8+ / 13.x), C++17 host compiler
- **Python (for `--prompt` / `--calibrate`):** Python 3 with `tokenizers` and `jinja2` (`pip install tokenizers jinja2`; `numpy` only needed for `scripts/inkd_tok.py --kl`)

---

## License & Upstream Attribution

Released under the [Apache License 2.0](LICENSE).

This project builds on and gratefully acknowledges:
- **Thinking Machines Lab** — [`thinkingmachines/Inkling-2-Small`](https://huggingface.co/thinkingmachines/Inkling-2-Small) base model architecture and weights (Apache-2.0).
- **Mia's AI Lab** — [`Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw`](https://huggingface.co/Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw) EXL3 quantization and the TensorFold Inkling-2, DSpark, and EXL3 CUDA kernels in `kernels/`.
- **Turboderp** — [`exllamav3`](https://github.com/turboderp-org/exllamav3) EXL3 trellis quantization format and MCG codebook.
