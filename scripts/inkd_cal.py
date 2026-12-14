#!/usr/bin/env python3
"""Generate a diverse multi-domain token sequence (~2048 tokens) to calibrate Inkling-2-Small hot-map."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inkd_tok import encode_text

CALIBRATION_TEXTS = [
    # 1. Python / Systems / Algorithms
    "Write a lock-free MPSC ring buffer in C++20 with acquire-release memory ordering, cache-line padding to prevent false sharing, and a concise correctness proof.",
    # 2. CUDA / GPU Kernel Engineering
    "Optimize a Blackwell sm_120a BF16xNF12 warp-specialized GEMV kernel using ld.global.nc, funnel shifts, and cp.async double buffering. Explain occupancy vs register pressure.",
    # 3. Olympiad Math / Linear Algebra
    "Prove that every real symmetric positive-definite matrix A admits a unique Cholesky factorization A = L L^T where L is lower triangular with strictly positive diagonal entries, and derive its flop count.",
    # 4. Agentic Bash / Debugging / Tool Use
    "You are debugging a Linux container where systemd services fail with ENOMEM despite 120 GiB free RAM. Inspect /proc/meminfo, cgroup v2 memory.max, vm.overcommit_memory, and ulimit -l to diagnose and fix the issue.",
    # 5. Distributed ML / RL / Research
    "Derive the clipped importance-sampling policy gradient objective (TIS-CISPO) with off-policy sequence-level truncation and explain why exact Dr.GRPO zero-sum group advantages prevent length bias.",
    # 6. General reasoning & concise prose
    "Compare sliding-window attention paired with periodic global layers against DeepSeek Sparse Attention (DSA) with a Lightning Indexer at 256K context length on a single 96 GB GPU.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        default=os.environ.get("INKD_MODEL_DIR", "./models/Inkling-2-Small-EXL3-2.55bpw"),
        help="Path to Inkling-2-Small EXL3 checkpoint directory (default: $INKD_MODEL_DIR)",
    )
    ap.add_argument("--target-len", type=int, default=2048)
    args = ap.parse_args()

    all_ids = []
    for txt in CALIBRATION_TEXTS:
        ids, _ = encode_text(args.model, txt, use_chat=True)
        all_ids.extend(ids)
    # Repeat with slight diversity if under target_len
    base = list(all_ids)
    while len(all_ids) < args.target_len:
        all_ids.extend(base)
    all_ids = all_ids[:args.target_len]
    sys.stderr.write(f"[inkd_cal] generated {len(all_ids)} diverse calibration tokens\n")
    print(",".join(str(x) for x in all_ids))


if __name__ == "__main__":
    main()
