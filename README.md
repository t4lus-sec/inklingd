# inklingd (`inkd`)

Native Blackwell (`sm_120a`) C++20/CUDA inference and OpenAI-compatible serving engine for **Inkling-2-Small EXL3** (48-layer MoE, 384 routed experts/layer — supports both [`Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw`](https://huggingface.co/Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw) and [`t4lus-sec/Inkling-2-Small-EXL3-2.33bpw-alltech`](https://huggingface.co/t4lus-sec/Inkling-2-Small-EXL3-2.33bpw-alltech) + [`t4lus-sec/quill-inkling2-small-adapters`](https://huggingface.co/t4lus-sec/quill-inkling2-small-adapters)).

**Highlights:**
- **Blackwell `sm_120a` ISA-Optimized Kernels:** Native `cvt.rn.bf16x2.e2m1x2` NVFP4 unpacking (guarded cleanly for CUDA 13.0 and 13.1+), branchless `mul1` EXL3 fused-multiply decode, CUDA-graphed MXFP8 dense backbone, and NVFP4 Block-8 lossless DSpark MTP speculative decoding.
- **2.33 bpw All-Tech + Grafted Shared Experts + StepFun B5 Latent Loop:** Native support for `mul1` EXL3 expert packs, NVFP4 grafted shared experts (`k_eff = 6`), LoRA + router + StepFun B5 recurrent latent loop (`L30–L35` with sparse Pass-2 compaction & knapsack expert pinning), and hot-swappable adapters via `POST /v1/reload_adapter`.
- **Dual-DMA EXL3 Expert Store:** Exact hits/bytes knapsack placement pinning hot EXL3 experts in VRAM (~77–80 GiB on a 96 GB card) and streaming cold experts from pinned host RAM overlapped with compute (`ColdNVMe = 0` on 122+ GiB workstations).
- **768K+ ShadowKV + Gate-2 8-Layer DSA + FP8 Global KV:** Long-context serving with GQA-8 `r=32` Lightning Indexer, FP8 E4M3 global KV cache, host-backed ShadowKV promotion, and disk KV checkpointing.
- **Dual-Bank Concurrency + Elastic `8×512K` Bank-1 Pool + Exact-Telemetry RLVR Slot:** Runs an interactive Bank-0 foreground session (MTP-4 + deterministic B5 halting + 768K ShadowKV) concurrently with an elastic 0–8 slot Bank-1 pool (with LRU NVMe KV revival, `STEP_MIXED` piggybacking, and per-slot `SET_SLOT_HALT` supporting exact-telemetry `logprobs` / `loop_actions` / `p_loop_trace` stochastic-halt RLVR rollouts on Bank-1 without disturbing Bank-0).
- **OpenAI-Compatible Server (`scripts/inkd_openai_server.py`):** Streaming SSE + non-streaming `/v1/chat/completions`, batched `/v1/batch_completions` (for `B=4..8` RLVR rollouts), vision tower support, and live CoT telemetry.

---

## Quickstart

### 1. Build (`inkd_bench` + `inkd_worker`)

```bash
git clone https://github.com/t4lus-sec/inklingd.git
cd inklingd

make -j16 all      # builds build/inkd_bench and build/inkd_worker (default: CUDA_ARCH=sm_120a)
make -j16 tests    # builds unit tests
```

Or run the guided setup script against an existing checkpoint directory:

```bash
./setup.sh --model-dir /path/to/Inkling-2-Small-EXL3-2.55bpw
pip install tokenizers jinja2
./run.sh --prompt "Write a lock-free ring buffer in C++20 and explain its memory ordering."
```

### 2. Serve with Quill Adapters (`inkd_openai_server.py`)

Download the 2.33 bpw expert shards from [`t4lus-sec/Inkling-2-Small-EXL3-2.33bpw-alltech`](https://huggingface.co/t4lus-sec/Inkling-2-Small-EXL3-2.33bpw-alltech) (merged with the 24 dense shards + config/tokenizer from [`Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw`](https://huggingface.co/Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw)) and the adapter stack from [`t4lus-sec/quill-inkling2-small-adapters`](https://huggingface.co/t4lus-sec/quill-inkling2-small-adapters):

```bash
python3 -u scripts/inkd_openai_server.py \
  --worker-bin ./build/inkd_worker \
  --model /path/to/Inkling-2-Small-EXL3-2.33bpw-alltech \
  --model-name inkling-2-small \
  --host 0.0.0.0 --port 8001 \
  --num-slots 1 --dual-bank-concurrency 1 --bank-fg-steps 4 --bank-bg-steps 1 \
  --max-context 786432 --kv-init-context 524288 \
  --elastic-bank1-max-slots 8 --elastic-bank1-total-context 524288 \
  --shadow-kv 1 --shadow-kv-cache-tokens 81920 --kv-fp8 1 \
  --dense-fmt mxfp8 --vram-expert-gib auto --vram-headroom 0.65 \
  --pinned-ram-gib 92.0 --ram-expert-gib 96.0 \
  --hot-map /path/to/hot_map_r19a_v2_k6sh_128k_diverse.txt \
  --dsa-weights /path/to/dsa_k6sh_r16v2_long128k.bin \
  --shared-experts /path/to/shared_experts_k6_final.safetensors --shared-fmt nvfp4 \
  --mtp 1 --mtp-weights /path/to/mtp_r15_t2cal.safetensors --mtp-fmt nvfp4 \
  --mtp-device-chain 1 --mtp-hot-vocab 32768 --mtp-depth 4 --suffix-draft 1 \
  --loop-b5 1 --loop-b5-tau-halt 0.5 --loop-b5-prefill-t2 1 --loop-b5-sparse-p2 1 \
  --loop-b5-pin-mode knapsack \
  --adapter /path/to/adapter_rl_48l_loop_b5_depth_r15_t2cal_k6sh_r26_q233tech.safetensors
```

### 3. Bank-1 Exact-Telemetry RLVR Rollout Requests

On a running dual-bank server (with Bank-0 serving deterministic MTP-4 chat), pass `"rl_rollout": true` (and `"priority": 20`, `"conversation_id": "bg:rlvr_<id>"`) to `/v1/chat/completions` to route onto Bank-1 with per-slot stochastic B5 halting (`SET_SLOT_HALT`), suffix speculation disabled, thinking-strip disabled, and exact `token_ids`, `logprobs`, `loop_actions`, and `p_loop_trace` returned on `choices[0]`.

---

## Repository Layout

```text
inklingd/
├── Makefile                        # Parallel C++20/sm_120a build for inkd_bench, inkd_worker, tests
├── setup.sh                        # Checkpoint validator, optional HF downloader, builder
├── run.sh                          # CLI launcher (--prompt, --bench, --calibrate)
├── src/
│   ├── inkling_engine.{hpp,cu}     # 48L Blackwell engine, B5 latent loop, ShadowKV, Elastic Bank-1
│   ├── inkd_worker.cpp             # Persistent stdio worker protocol (dual-bank, batch, SET_SLOT_HALT)
│   ├── main.cpp                    # CLI parity check & prefill/decode benchmark harness
│   ├── expert_store.hpp            # Dual-DMA VRAM + pinned RAM EXL3 expert cache & knapsack packer
│   ├── inkd_kernels.cuh            # MXFP8, NVFP4, NF12, B5 loop, short-conv, and fusion CUDA kernels
│   ├── inkd_decode_fast.cuh        # Fast M=1 Blackwell decode kernels (CUDA 13.0 & 13.1+ guarded)
│   ├── inkd_dsa.cuh                # Gate-2 8-layer DSA Lightning Indexer & FP8 global KV kernels
│   ├── inkd_shadow_kv.hpp          # Host-backed ShadowKV manager
│   ├── inkd_lora.cuh               # LoRA + router + B5 Pass-2 adapter kernels
│   ├── inkd_suffix_draft.hpp       # Single-slot & batched suffix copy-drafter
│   ├── slot_prefix_cache.hpp       # Multi-slot KV prefix cache & disk-revival index
│   └── wrap_*.cu                   # Thin CUDA compilation units for attention, ops, DSpark, EXL3
├── kernels/                        # Minimal EXL3 & Inkling-2/DSpark CUDA kernel closure
└── scripts/
    ├── inkd_openai_server.py       # OpenAI-compatible HTTP/SSE + Elastic Bank-1 + RLVR batch server
    ├── inkd_vision*.py             # Multimodal vision tower helpers
    ├── inkd_tok.py / inkd_cal.py   # Chat-template tokenizer & hot-map calibration generator
    └── test_*.py                   # Scheduler & Elastic Bank-1 unit tests
```

### Requirements

- **GPU:** NVIDIA Blackwell (`sm_120a`, e.g., RTX PRO 6000 Blackwell 96 GB)
- **Software:** Linux x86_64, CUDA Toolkit with `sm_120a` support (12.8+ / 13.x), C++20 host compiler (`g++`)
- **Python:** Python 3 with `tokenizers` and `jinja2` (`pip install tokenizers jinja2`; `pillow`/`numpy` for vision/KL verification)

---

## License & Upstream Attribution

Released under the [Apache License 2.0](LICENSE).

This project builds on and gratefully acknowledges:
- **Thinking Machines Lab** — [`thinkingmachines/Inkling-2-Small`](https://huggingface.co/thinkingmachines/Inkling-2-Small) base model architecture and weights (Apache-2.0).
- **Mia's AI Lab** — [`Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw`](https://huggingface.co/Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw) EXL3 quantization and the TensorFold Inkling-2, DSpark, and EXL3 CUDA kernels in `kernels/`.
- **Turboderp** — [`exllamav3`](https://github.com/turboderp-org/exllamav3) EXL3 trellis quantization format and MCG codebook.
