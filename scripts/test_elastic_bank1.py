#!/usr/bin/env python3
"""Comprehensive CPU-only unit tests for the Elastic Bank-1 Subagent Pool + Disk KV Revival in inkd_v2.

ZERO GPU contact! Uses a strict stateful mock worker + real subprocess pipe stub + real ThreadingHTTPServer.

Covers:
  1. Dynamic scale-up 0 -> 1 -> 4 -> 8 & strict 512K (524,288) total-budget enforcement
     (8x64K, 4x128K, 2x256K, mixed 256K+4x64K, and saturation queuing for 3x256K)
  2. PREFILL_FORK + STEP_MIXED + STEP_BATCH routing for Bank 1 while Bank 0 interleaves 2:1
     with isolated ShadowKV + MTP-4
  3. Multi-turn Bank-1 VRAM prefix cache preservation & idle LRU slot eviction
  4. Idle timeout scale-down (8 -> 0) + PROMOTE_VRAM + /health, /v1/models, /metrics telemetry
     (including kv_pool_tokens = bank0_context + elastic_bank1_total_context & worker_lanes)
  5. Disk KV persistence (INKDSK01 atomic save) + graceful shutdown flush + full server restart
     -> automatic lazy disk KV revival (delta-only prefill!)
  6. Idle scale-down (8 -> 0) -> flush dirty slots to disk + PROMOTE_VRAM -> subagent returns
     -> automatic disk revival
  7. Model/adapter fingerprint mismatch (e.g. r24 -> r25) & live reload_adapter -> stale .kvbin
     cleanly rejected/pruned and safely cold-prefilled
  8. elastic_bank1_kv_max_gib strict LRU disk cap enforcement
  9. Real subprocess WorkerClient wire protocol (7-field READY + all elastic/disk commands)
     + zero-overhead legacy guardrail when --elastic-bank1-max-slots 0
"""
import array
import concurrent.futures
import http.client
import json
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import inkd_openai_server as srv  # noqa: E402


EOS_ID = 999
DEFAULT_MODEL_FP = 0x1122334455667788
DEFAULT_ADAPTER_FP = 0xAABBCCDDEEFF0011


class DummyCodec:
    eos_id = EOS_ID

    class _Tok:
        def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
            return " ".join(f"t{i}" for i in ids if i != EOS_ID)

    def __init__(self) -> None:
        self.tok = self._Tok()
        self.t_begin_msg = 900
        self.t_end_msg = 901
        self.t_content_think = 902
        self.t_content_text = 903
        self.t_content_tool_json = 904
        self.t_content_tool_text = 905
        self.special_by_id = {EOS_ID: "<|end_of_message|>"}


def write_fake_kvbin(
    path: str,
    tokens: List[int],
    model_fp: int,
    adapter_fp: int,
    ring_cap: int = 8192,
    extra_payload_bytes: int = 4096,
    magic: bytes = b"INKDSK01",
    version: int = 1,
    truncate: bool = False,
) -> int:
    """Write a structurally valid (or intentionally malformed) INKDSK01 `.kvbin` file atomically."""
    pos = len(tokens)
    arr = array.array("i", tokens)
    if sys.byteorder != "little":
        arr.byteswap()
    tok_raw = arr.tobytes()
    extra = b"\x5A" * max(0, extra_payload_bytes)
    payload_bytes = len(tok_raw) + len(extra)
    hdr = srv._SLOT_KV_HDR_STRUCT.pack(
        magic,
        version,
        0x7,  # dsa | kv_fp8 | loop_b5
        int(model_fp),
        int(adapter_fp),
        pos,
        ring_cap,
        min(pos, 1024),
        1,  # kv_fp8
        6488064,  # conv_slot_bytes
        0, 0, 0, 0, 0, 0, 0, 0,
        payload_bytes,
        0, 0,
    )
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        if truncate:
            fp.write(tok_raw[: max(0, len(tok_raw) // 2)])
        else:
            fp.write(tok_raw)
            fp.write(extra)
    os.replace(tmp, path)
    return os.path.getsize(path)


def collect_stream(gen) -> Tuple[List[int], Dict[str, Any]]:
    toks: List[int] = []
    meta: Dict[str, Any] = {
        "prefill_n": 0,
        "cached_n": 0,
        "finish_reason": None,
        "error": None,
    }
    for ev in gen:
        kind = ev[0]
        if kind == "PREFILL":
            meta["prefill_n"] = int(ev[1])
            meta["cached_n"] = int(ev[2])
        elif kind == "TOK":
            toks.extend(int(t) for t in ev[1])
        elif kind == "DONE":
            meta["finish_reason"] = str(ev[1])
            meta["total_emitted"] = int(ev[2])
        elif kind == "ERR":
            meta["error"] = str(ev[1])
    return toks, meta


class ElasticMockWorker:
    """Strict stateful mock worker enforcing Bank-0 isolation, Bank-1 512K budget, VRAM evict/promote, and INKDSK01."""

    SWA_BYTES_PER_SLOT = 335_544_320  # 320 MiB
    GLOB_BYTES_PER_TOK = 18_880       # 18.4375 KiB/tok

    def __init__(
        self,
        max_context: int = 786432,
        kv_init_context: int = 524288,
        elastic_max_slots: int = 8,
        elastic_total_context: int = 524288,
        elastic_init_ring: int = 8192,
        model_fp: int = DEFAULT_MODEL_FP,
        adapter_fp: int = DEFAULT_ADAPTER_FP,
        step_sleep_s: float = 0.001,
        b0_mtp_burst: int = 4,
        kvbin_extra_bytes: int = 4096,
    ) -> None:
        self.lock = srv.PriorityLock()
        self.num_slots = 1
        self.max_context = max_context
        self.kv_init_context = kv_init_context
        self.scratch_context = elastic_total_context if elastic_max_slots > 0 else 262144
        self.elastic_bank1_max_slots = elastic_max_slots
        self.elastic_bank1_total_context = elastic_total_context
        self.elastic_bank1_init_ring = elastic_init_ring
        self.model_fingerprint = model_fp
        self.adapter_fingerprint = adapter_fp
        self.adapter_path = ""
        self.adapter_rank = 0
        self.steer_state = {"vec": "", "scale": 0.0, "l0": 12, "l1": 47, "mode": 0}
        self.step_sleep_s = step_sleep_s
        self.b0_mtp_burst = b0_mtp_burst
        self.kvbin_extra_bytes = kvbin_extra_bytes

        # Bank 0 isolated state (ShadowKV + MTP-4)
        self.b0_cache: List[int] = []
        self.b0_sess: Optional[Dict[str, Any]] = None

        # Bank 1 elastic slot state
        K = max(1, elastic_max_slots)
        self.b1_alloc: List[bool] = [False] * K
        self.b1_ring: List[int] = [0] * K
        self.b1_tokens: List[List[int]] = [[] for _ in range(K)]
        self.b1_seed: List[int] = [0] * K
        self.b1_gen_idx: List[int] = [0] * K
        self.b1_target_len: List[int] = [6] * K

        # Simulated VRAM expert pool tracking
        self.vram_experts_max = 7961
        self.vram_experts_cur = 7961
        self.evicted_vram_bytes_outstanding = 0
        self.max_observed_ring_sum = 0
        self.max_observed_alloc_slots = 0

        # Call traces
        self.exec_trace: List[Tuple[str, Any]] = []
        self.alloc_calls: List[Tuple[int, int, int]] = []
        self.free_calls: List[Tuple[int, bool]] = []
        self.reclaim_all_calls: int = 0
        self.promote_vram_calls: int = 0
        self.prefill_fork_calls: List[Tuple[int, int, List[int]]] = []
        self.fork_slot_calls: List[Tuple[int, List[int], int]] = []
        self.prefill_multi_calls: List[List[Tuple[int, bool, int]]] = []
        self.prefill_slot_calls: List[Tuple[int, bool, int]] = []
        self.step_batch_calls: List[List[int]] = []
        self.step_mixed_calls: List[List[Tuple[int, str, int]]] = []
        self.save_slot_calls: List[Tuple[int, str, int]] = []
        self.load_slot_calls: List[Tuple[int, str, str]] = []
        self.on_b1_step_hook: Optional[Any] = None
        self.force_load_stale: bool = False

    def _pow2_ring(self, need: int) -> int:
        r = max(2048, self.elastic_bank1_init_ring)
        while r < need:
            r <<= 1
        return r

    def _check_budget(self) -> int:
        tot = sum(self.b1_ring[s] for s in range(len(self.b1_ring)) if self.b1_alloc[s])
        assert tot <= self.elastic_bank1_total_context, (
            f"Budget exceeded! sum(rings)={tot} > total_context={self.elastic_bank1_total_context}, "
            f"rings={self.b1_ring}"
        )
        if tot > self.max_observed_ring_sum:
            self.max_observed_ring_sum = tot
        n_al = sum(1 for a in self.b1_alloc if a)
        if n_al > self.max_observed_alloc_slots:
            self.max_observed_alloc_slots = n_al
        return tot

    def _slot_bytes(self, ring: int) -> int:
        return self.SWA_BYTES_PER_SLOT + ring * self.GLOB_BYTES_PER_TOK

    def _target_len_for(self, toks: List[int]) -> int:
        if toks and 1000 < toks[0] < 1500:
            return toks[0] - 1000
        return 6

    def _b1_next_tok(self, slot: int, seed: int) -> Tuple[int, float]:
        idx = self.b1_gen_idx[slot]
        tlen = self.b1_target_len[slot]
        self.b1_gen_idx[slot] = idx + 1
        if idx >= tlen - 1:
            return EOS_ID, -0.05
        tag = self.b1_tokens[slot][-1] % 100 if self.b1_tokens[slot] else 0
        return 3000 + ((seed % 23) * 100) + ((tag % 10) * 10) + (idx % 10), -0.15

    def _b1_finish_pf(self, slot: int, seed: int, pf_ms: float) -> Dict[str, Any]:
        assert self.b1_alloc[slot], f"Slot {slot} used without allocation!"
        assert len(self.b1_tokens[slot]) <= self.b1_ring[slot], (
            f"Slot {slot} overflow: pos={len(self.b1_tokens[slot])} > ring={self.b1_ring[slot]}"
        )
        self.b1_seed[slot] = seed
        self.b1_target_len[slot] = self._target_len_for(self.b1_tokens[slot])
        self.b1_gen_idx[slot] = 0
        ft, lp = self._b1_next_tok(slot, seed)
        return {
            "slot": slot,
            "pos": len(self.b1_tokens[slot]),
            "first_token_id": ft,
            "logprob": lp,
            "prefill_ms": pf_ms,
        }

    # --- Bank 0 (ShadowKV + MTP-4) ---
    def _bank_open_unlocked(
        self,
        bank: int,
        prompt_ids: List[int],
        max_tokens: int,
        eos_id: int,
        temperature: float,
        top_p: float,
        seed: int,
        image_spans: Any = None,
        pin_ckpt: bool = False,
    ) -> Dict[str, Any]:
        assert bank == 0, f"Expected bank=0 for isolated ShadowKV, got {bank}"
        clen = 0
        lim = min(len(self.b0_cache), len(prompt_ids) - 1)
        while clen < lim and self.b0_cache[clen] == prompt_ids[clen]:
            clen += 1
        self.b0_sess = {
            "prompt": list(prompt_ids),
            "cached_n": clen,
            "pf_done": clen,
            "max_tokens": max_tokens,
            "eos_id": eos_id,
            "emitted": 0,
            "target_len": self._target_len_for(prompt_ids),
            "seed": seed,
        }
        self.exec_trace.append(("B0_OPEN", len(prompt_ids)))
        return {
            "bank": 0,
            "prompt_n": len(prompt_ids),
            "cached_n": clen,
            "cache_src": "ram" if clen > 0 else "cold",
        }

    def _bank_prefill_unlocked(self, bank: int, chunk_tokens: int) -> Tuple[Any, ...]:
        assert bank == 0 and self.b0_sess is not None
        if self.step_sleep_s > 0:
            time.sleep(self.step_sleep_s)
        s = self.b0_sess
        tot = len(s["prompt"])
        s["pf_done"] = min(tot, s["pf_done"] + max(1, chunk_tokens))
        self.exec_trace.append(("B0_PREFILL", s["pf_done"]))
        if s["pf_done"] < tot:
            return ("BPROG", 0, s["pf_done"], tot, s["cached_n"], "cold", 50000.0, 0)
        self.b0_cache = list(s["prompt"])
        ft = 8000 + (s["seed"] % 50)
        s["emitted"] = 1
        is_done = (s["emitted"] >= s["max_tokens"]) or (s["emitted"] >= s["target_len"])
        if is_done:
            self.b0_sess = None
        return ("BPF_DONE", 0, tot, s["cached_n"], 2.0, ft, is_done, "stop" if is_done else "")

    def _bank_step_unlocked(self, bank: int) -> Tuple[Any, ...]:
        assert bank == 0 and self.b0_sess is not None
        if self.step_sleep_s > 0:
            time.sleep(self.step_sleep_s)
        s = self.b0_sess
        rem_target = max(1, s["target_len"] - s["emitted"])
        rem_max = max(1, s["max_tokens"] - s["emitted"])
        take = min(self.b0_mtp_burst, rem_target, rem_max)
        toks = []
        hit_eos = False
        for _ in range(take):
            s["emitted"] += 1
            if s["emitted"] >= s["target_len"]:
                toks.append(EOS_ID)
                hit_eos = True
                break
            t = 8100 + s["emitted"]
            toks.append(t)
            self.b0_cache.append(t)
        is_done = hit_eos or (s["emitted"] >= s["max_tokens"])
        fin = "stop" if hit_eos else ("length" if is_done else "")
        tot_em = s["emitted"]
        self.exec_trace.append(("B0_STEP", len(toks)))
        if is_done:
            self.b0_sess = None
        return ("BSTEP", 0, is_done, fin, tot_em, 5.0, 1, toks)

    def _bank_abort_unlocked(self, bank: int) -> None:
        assert bank == 0
        self.b0_sess = None
        self.exec_trace.append(("B0_ABORT", 0))

    # --- Elastic Bank-1 Control ---
    def _elastic_alloc_slot_unlocked(self, slot: int, min_ring: int = 0) -> Dict[str, Any]:
        want = self._pow2_ring(max(self.elastic_bank1_init_ring, min_ring))
        old_alloc = self.b1_alloc[slot]
        old_ring = self.b1_ring[slot] if old_alloc else 0
        if old_alloc and old_ring >= want:
            return {
                "slot": slot,
                "ring": old_ring,
                "evicted_bytes": 0,
                "total_ring": self._check_budget(),
            }
        delta_ring = want - old_ring
        tot_now = sum(self.b1_ring[s] for s in range(len(self.b1_ring)) if self.b1_alloc[s])
        if tot_now + delta_ring > self.elastic_bank1_total_context:
            raise RuntimeError(
                f"Bank-1 total_context budget exceeded: {tot_now} + {delta_ring} > {self.elastic_bank1_total_context}"
            )
        delta_bytes = self._slot_bytes(want) - (self._slot_bytes(old_ring) if old_alloc else 0)
        self.b1_alloc[slot] = True
        self.b1_ring[slot] = want
        self.evicted_vram_bytes_outstanding += delta_bytes
        evicted_exp = max(1, delta_bytes // (4 * 1024 * 1024))
        self.vram_experts_cur = max(0, self.vram_experts_cur - evicted_exp)
        tot_after = self._check_budget()
        self.alloc_calls.append((slot, want, delta_bytes))
        self.exec_trace.append(("B1_ALLOC", (slot, want)))
        return {
            "slot": slot,
            "ring": want,
            "evicted_bytes": delta_bytes,
            "total_ring": tot_after,
        }

    def _elastic_free_slot_unlocked(self, slot: int, promote: bool = False) -> Dict[str, Any]:
        freed_b = self._slot_bytes(self.b1_ring[slot]) if self.b1_alloc[slot] else 0
        self.b1_alloc[slot] = False
        self.b1_ring[slot] = 0
        self.b1_tokens[slot] = []
        prom_b = 0
        if promote and freed_b > 0:
            prom_b = min(freed_b, self.evicted_vram_bytes_outstanding)
            self.evicted_vram_bytes_outstanding -= prom_b
            self.vram_experts_cur = min(self.vram_experts_max, self.vram_experts_cur + max(1, prom_b // (4 * 1024 * 1024)))
            self.promote_vram_calls += 1
        self.free_calls.append((slot, bool(promote)))
        self.exec_trace.append(("B1_FREE", slot))
        return {
            "slot": slot,
            "freed_bytes": freed_b,
            "promoted_bytes": prom_b,
            "total_ring": self._check_budget(),
        }

    def _elastic_reclaim_all_unlocked(self) -> Dict[str, Any]:
        freed_slots = sum(1 for a in self.b1_alloc if a)
        freed_b = sum(self._slot_bytes(self.b1_ring[s]) for s in range(len(self.b1_ring)) if self.b1_alloc[s])
        for s in range(len(self.b1_alloc)):
            self.b1_alloc[s] = False
            self.b1_ring[s] = 0
            self.b1_tokens[s] = []
        prom_b = self.evicted_vram_bytes_outstanding
        self.evicted_vram_bytes_outstanding = 0
        self.vram_experts_cur = self.vram_experts_max
        self.reclaim_all_calls += 1
        self.promote_vram_calls += 1
        self.exec_trace.append(("B1_RECLAIM_ALL", freed_slots))
        return {
            "freed_slots": freed_slots,
            "freed_bytes": freed_b,
            "promoted_bytes": prom_b,
            "vram_experts": self.vram_experts_cur,
        }

    def _promote_vram_unlocked(self, budget_bytes: int = 0) -> Dict[str, Any]:
        prom_b = self.evicted_vram_bytes_outstanding if budget_bytes <= 0 else min(budget_bytes, self.evicted_vram_bytes_outstanding)
        self.evicted_vram_bytes_outstanding -= prom_b
        self.vram_experts_cur = self.vram_experts_max if self.evicted_vram_bytes_outstanding == 0 else self.vram_experts_cur
        self.promote_vram_calls += 1
        return {
            "status": "ok",
            "promoted_bytes": prom_b,
            "promoted_gib": prom_b / float(1 << 30),
            "vram_experts": self.vram_experts_cur,
        }

    def promote_vram(self, budget_bytes: int = 0) -> Dict[str, Any]:
        with self.lock:
            return self._promote_vram_unlocked(budget_bytes)

    def _get_kv_fingerprint_unlocked(self) -> Tuple[int, int]:
        return self.model_fingerprint, self.adapter_fingerprint

    def reload_adapter(self, adapter_path: str) -> Dict[str, Any]:
        self.adapter_path = adapter_path
        # Deterministic new fingerprint when adapter changes
        self.adapter_fingerprint = (self.adapter_fingerprint ^ 0x0F0F0F0F0F0F0F0F) + (len(adapter_path) * 131 + 1)
        for s in range(len(self.b1_tokens)):
            self.b1_tokens[s] = []
        self.b0_cache = []
        return {
            "status": "ok",
            "adapter_path": adapter_path,
            "rank": 16 if adapter_path else 0,
            "reload_ms": 12.5,
            "model_fingerprint": f"{self.model_fingerprint:016x}",
            "adapter_fingerprint": f"{self.adapter_fingerprint:016x}",
        }

    # --- Bank-1 Disk KV Save/Load ---
    def _save_slot_kv_unlocked(self, slot: int, path: str) -> Dict[str, Any]:
        assert self.b1_alloc[slot], f"SAVE_SLOT_KV on unallocated slot {slot}"
        toks = list(self.b1_tokens[slot])
        pos = len(toks)
        fbytes = write_fake_kvbin(
            path,
            toks,
            self.model_fingerprint,
            self.adapter_fingerprint,
            ring_cap=self.b1_ring[slot],
            extra_payload_bytes=self.kvbin_extra_bytes,
        )
        self.save_slot_calls.append((slot, path, pos))
        self.exec_trace.append(("B1_SAVE_KV", (slot, pos)))
        return {"slot": slot, "pos": pos, "bytes": fbytes, "save_ms": 18.0}

    def _load_slot_kv_unlocked(self, slot: int, path: str, min_ring: int = 0) -> Dict[str, Any]:
        if self.force_load_stale:
            self.load_slot_calls.append((slot, path, "stale"))
            return {"status": "stale", "slot": slot, "reason": "forced_stale"}
        entry, err = srv.Bank1DiskKvStore._read_header_and_tokens(
            path, self.model_fingerprint, self.adapter_fingerprint
        )
        if entry is None:
            self.load_slot_calls.append((slot, path, f"stale:{err}"))
            return {"status": "stale", "slot": slot, "reason": err or "mismatch"}
        pos = int(entry["pos"])
        want = max(self.elastic_bank1_init_ring, pos + 2, min_ring)
        alloc_res = self._elastic_alloc_slot_unlocked(slot, want)
        self.b1_tokens[slot] = list(entry["tokens"])
        self.load_slot_calls.append((slot, path, "ok"))
        self.exec_trace.append(("B1_LOAD_KV", (slot, pos)))
        return {
            "status": "ok",
            "slot": slot,
            "pos": pos,
            "ring": int(alloc_res["ring"]),
            "bytes": int(entry["bytes"]),
            "load_ms": 22.0,
        }

    # --- Bank-1 Batched Execution ---
    def _prefill_slot_unlocked(
        self,
        slot: int,
        token_ids: List[int],
        append: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
    ) -> Dict[str, Any]:
        if self.step_sleep_s > 0:
            time.sleep(self.step_sleep_s)
        self.prefill_slot_calls.append((slot, bool(append), len(token_ids)))
        self.exec_trace.append(("B1_PF_SLOT", (slot, bool(append), len(token_ids))))
        if append:
            self.b1_tokens[slot].extend(token_ids)
        else:
            self.b1_tokens[slot] = list(token_ids)
        return self._b1_finish_pf(slot, seed, 1.0)

    def _prefill_multi_unlocked(self, items: List[Dict[str, Any]]) -> Tuple[float, List[Dict[str, Any]]]:
        if self.step_sleep_s > 0:
            time.sleep(self.step_sleep_s)
        self.prefill_multi_calls.append([(int(it["slot"]), bool(it["append"]), len(it["token_ids"])) for it in items])
        self.exec_trace.append(("B1_PF_MULTI", [int(it["slot"]) for it in items]))
        out = []
        for it in items:
            sl = int(it["slot"])
            if it["append"]:
                self.b1_tokens[sl].extend(it["token_ids"])
            else:
                self.b1_tokens[sl] = list(it["token_ids"])
            out.append(self._b1_finish_pf(sl, int(it.get("seed", 42)), 1.5))
        return 1.5, out

    def _fork_slot_unlocked(self, src_slot: int, dst_slots: List[int]) -> Dict[str, Any]:
        self.fork_slot_calls.append((int(src_slot), [int(d) for d in dst_slots], len(self.b1_tokens[src_slot])))
        self.exec_trace.append(("B1_FORK", (int(src_slot), list(dst_slots))))
        for d in dst_slots:
            assert self.b1_alloc[int(d)], f"FORK_SLOT dst {d} not allocated"
            self.b1_tokens[int(d)] = list(self.b1_tokens[int(src_slot)])
        return {"src_slot": int(src_slot), "pos": len(self.b1_tokens[int(src_slot)]), "fork_ms": 0.4}

    def _prefill_fork_unlocked(
        self,
        src_slot: int,
        token_ids: List[int],
        targets: List[Dict[str, Any]],
    ) -> Tuple[float, float, List[Dict[str, Any]]]:
        if self.step_sleep_s > 0:
            time.sleep(self.step_sleep_s)
        t_slots = [int(t["slot"]) for t in targets]
        self.prefill_fork_calls.append((int(src_slot), len(token_ids), t_slots))
        self.exec_trace.append(("B1_PREFILL_FORK", t_slots))
        self.b1_tokens[int(src_slot)] = list(token_ids)
        for sl in t_slots:
            assert self.b1_alloc[sl], f"PREFILL_FORK target slot {sl} not allocated"
            if sl != int(src_slot):
                self.b1_tokens[sl] = list(token_ids)
        out = [self._b1_finish_pf(int(t["slot"]), int(t.get("seed", 42)), 2.0) for t in targets]
        return 2.0, 0.4, out

    def _step_mixed_unlocked(self, items: List[Dict[str, Any]]) -> Tuple[float, List[Dict[str, Any]]]:
        if self.step_sleep_s > 0:
            time.sleep(self.step_sleep_s)
        summary = [(int(it["slot"]), str(it["mode"]), len(it["token_ids"])) for it in items]
        self.step_mixed_calls.append(summary)
        self.exec_trace.append(("B1_MIXED", summary))
        out = []
        for it in items:
            sl = int(it["slot"])
            mode = str(it["mode"])
            toks = list(it["token_ids"])
            sd = int(it.get("seed", 42))
            assert self.b1_alloc[sl], f"STEP_MIXED on unallocated slot {sl}"
            if mode == "D":
                assert len(toks) == 1
                self.b1_tokens[sl].append(toks[0])
                assert len(self.b1_tokens[sl]) <= self.b1_ring[sl]
                nt, lp = self._b1_next_tok(sl, sd)
                out.append({
                    "slot": sl,
                    "pos": len(self.b1_tokens[sl]),
                    "sampled": True,
                    "next_token_id": nt,
                    "logprob": lp,
                    "step_ms": 1.2,
                })
            else:
                append = mode in ("A", "a")
                sample_last = mode in ("P", "A")
                if append:
                    self.b1_tokens[sl].extend(toks)
                else:
                    self.b1_tokens[sl] = list(toks)
                assert len(self.b1_tokens[sl]) <= self.b1_ring[sl]
                if sample_last:
                    pf = self._b1_finish_pf(sl, sd, 1.2)
                    out.append({
                        "slot": sl,
                        "pos": pf["pos"],
                        "sampled": True,
                        "next_token_id": pf["first_token_id"],
                        "logprob": pf["logprob"],
                        "step_ms": 1.2,
                    })
                else:
                    out.append({
                        "slot": sl,
                        "pos": len(self.b1_tokens[sl]),
                        "sampled": False,
                        "next_token_id": -1,
                        "logprob": 0.0,
                        "step_ms": 1.2,
                    })
        if self.on_b1_step_hook is not None:
            self.on_b1_step_hook()
        return 1.2, out

    def _step_batch_unlocked(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if self.step_sleep_s > 0:
            time.sleep(self.step_sleep_s)
        slots = [int(it["slot"]) for it in items]
        self.step_batch_calls.append(slots)
        self.exec_trace.append(("B1_BATCH", slots))
        out = []
        for it in items:
            sl = int(it["slot"])
            assert self.b1_alloc[sl], f"STEP_BATCH on unallocated slot {sl}"
            self.b1_tokens[sl].append(int(it["token_id"]))
            assert len(self.b1_tokens[sl]) <= self.b1_ring[sl]
            nt, lp = self._b1_next_tok(sl, int(it.get("seed", 42)))
            out.append({
                "slot": sl,
                "next_token_id": nt,
                "logprob": lp,
                "step_ms": 1.0,
            })
        if self.on_b1_step_hook is not None:
            self.on_b1_step_hook()
        return out


class TestElasticBank1Pool(unittest.TestCase):
    def test_1_dynamic_scale_up_and_512k_budget_enforcement(self) -> None:
        """0 -> 1 -> 4 -> 8 dynamic slot scale-up & strict 512K budget across 8x64K, 4x128K, 2x256K, mixed & saturated."""
        w = ElasticMockWorker(step_sleep_s=0.002)
        sched = srv.ElasticDualBankScheduler(
            w, max_slots=8, total_context=524288, init_ring=8192,
            idle_reclaim_s=60.0, coalesce_ms=10.0, mixed_budget=65536,
        )
        try:
            # 0) Idle state holds 0 allocated slots and 0 VRAM overhead
            st0 = sched.snapshot_elastic_stats()
            self.assertEqual(st0["allocated_slots"], 0)
            self.assertEqual(st0["total_ring_tokens"], 0)
            self.assertEqual(st0["vram_evicted_gib"], 0.0)

            # 1) Scale 0 -> 1 (single 8K slot)
            t1, m1 = collect_stream(sched.submit_stream(
                bank=1, priority=10, prompt_ids=[1004] + [50] * 100,
                max_tokens=8, eos_id=EOS_ID, temperature=0.0, top_p=1.0, seed=1,
            ))
            self.assertIsNone(m1["error"])
            self.assertEqual(m1["finish_reason"], "stop")
            self.assertEqual(sched.snapshot_elastic_stats()["allocated_slots"], 1)
            self.assertEqual(sched.snapshot_elastic_stats()["total_ring_tokens"], 8192)

            # 2) Scale 1 -> 4 -> 8 concurrently at 64K each (8 * 64K = 512K exact!)
            def _run_b1(prompt_len: int, tag: int, gen_len: int = 6):
                p = [1000 + gen_len, tag] + [tag % 97 + 1] * (prompt_len - 2)
                return collect_stream(sched.submit_stream(
                    bank=1, priority=10, prompt_ids=p, max_tokens=gen_len + 2,
                    eos_id=EOS_ID, temperature=0.7, top_p=0.95, seed=tag,
                ))

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(_run_b1, 50000, i + 10, 6) for i in range(8)]
                results = [f.result() for f in futs]
            for toks, meta in results:
                self.assertIsNone(meta["error"])
                self.assertEqual(meta["finish_reason"], "stop")
                self.assertEqual(len(toks), 6)

            st8 = sched.snapshot_elastic_stats()
            self.assertEqual(st8["allocated_slots"], 8)
            self.assertEqual(st8["total_ring_tokens"], 524288)
            self.assertEqual(st8["max_concurrent_bank1_slots"], 8)
            self.assertGreater(st8["vram_evicted_gib"], 5.0)
            self.assertLessEqual(w.max_observed_ring_sum, 524288)

            # 3) 4 x 128K (= 512K total; automatically evicts idle 64K slots to fit!)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(_run_b1, 100000, 100 + i, 5) for i in range(4)]
                res4 = [f.result() for f in futs]
            for toks, meta in res4:
                self.assertIsNone(meta["error"])
                self.assertEqual(len(toks), 5)
            self.assertLessEqual(w.max_observed_ring_sum, 524288)
            self.assertEqual(sum(sched.snapshot_elastic_stats()["slot_rings"]), 524288)

            # 4) Mixed 256K + 4 x 64K (= 512K exact!)
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
                futs = [ex.submit(_run_b1, 200000, 200, 5)] + [
                    ex.submit(_run_b1, 40000, 210 + i, 5) for i in range(4)
                ]
                res_mix = [f.result() for f in futs]
            for toks, meta in res_mix:
                self.assertIsNone(meta["error"])
                self.assertEqual(len(toks), 5)
            self.assertLessEqual(w.max_observed_ring_sum, 524288)

            # 5) Saturation test: 3 x 256K (= 768K > 512K budget!) -> max 2 run concurrently, 3rd queues cleanly!
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                futs = [ex.submit(_run_b1, 200000, 300 + i, 6) for i in range(3)]
                res3 = [f.result() for f in futs]
            for toks, meta in res3:
                self.assertIsNone(meta["error"])
                self.assertEqual(meta["finish_reason"], "stop")
                self.assertEqual(len(toks), 6)
            self.assertLessEqual(w.max_observed_ring_sum, 524288)
        finally:
            sched.close()

    def test_2_prefill_fork_step_mixed_step_batch_and_bank0_2to1_interleaving(self) -> None:
        """PREFILL_FORK + STEP_MIXED + STEP_BATCH on Bank 1 while Bank 0 interleaves 2:1 with ShadowKV + MTP-4."""
        w = ElasticMockWorker(step_sleep_s=0.004, b0_mtp_burst=4)
        sched = srv.ElasticDualBankScheduler(
            w, max_slots=8, total_context=524288, init_ring=8192,
            fg_steps=2, bg_steps=1, coalesce_ms=25.0, mixed_budget=256,
        )
        try:
            # Phase A: 4 identical Bank-1 prompts -> PREFILL_FORK, plus late 5th -> STEP_MIXED piggyback!
            shared_prompt = [1014] + [42 + (i % 50) for i in range(400)]
            late_triggered = threading.Event()
            late_fut_holder: List[Any] = []

            def _run_b1_prompt(prompt: List[int], seed: int):
                return collect_stream(sched.submit_stream(
                    bank=1, priority=10, prompt_ids=prompt, max_tokens=20,
                    eos_id=EOS_ID, temperature=0.7, top_p=0.95, seed=seed,
                ))

            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                def _on_step():
                    if not late_triggered.is_set() and len(w.step_batch_calls) >= 1:
                        late_triggered.set()
                        late_prompt = [1005, 77] + [99] * 320
                        late_fut_holder.append(ex.submit(_run_b1_prompt, late_prompt, 55))

                w.on_b1_step_hook = _on_step
                futs4 = [ex.submit(_run_b1_prompt, shared_prompt, 10 + i) for i in range(4)]
                res4 = [f.result() for f in futs4]
                self.assertTrue(late_triggered.is_set())
                late_res = late_fut_holder[0].result()
                w.on_b1_step_hook = None

            for toks, meta in res4:
                self.assertIsNone(meta["error"])
                self.assertEqual(meta["finish_reason"], "stop")
            # Distinct per-seed outputs despite 1 shared PREFILL_FORK!
            self.assertEqual(len({tuple(r[0]) for r in res4}), 4)
            self.assertIsNone(late_res[1]["error"])

            st = sched.snapshot_elastic_stats()
            self.assertGreaterEqual(st["prefill_fork_calls"], 1)
            self.assertEqual(st["fork_saved_tokens"], 3 * len(shared_prompt))
            self.assertGreaterEqual(st["step_mixed_calls"], 1)
            self.assertGreaterEqual(st["step_batch_calls"], 1)

            # Phase B: Concurrent Bank-0 (ShadowKV + MTP-4) + 4 Bank-1 subagents -> 2:1 fg:bg interleaving!
            w.exec_trace.clear()
            b0_prompt = [1060] + [11] * 128  # 60 tokens -> ~15 MTP-4 steps on Bank 0
            b1_prompt_b = [1018] + [22 + (i % 30) for i in range(128)]

            def _run_b0():
                return collect_stream(sched.submit_stream(
                    bank=0, priority=0, prompt_ids=b0_prompt, max_tokens=80,
                    eos_id=EOS_ID, temperature=0.0, top_p=1.0, seed=7,
                ))

            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
                f_b0 = ex.submit(_run_b0)
                f_b1s = [ex.submit(_run_b1_prompt, b1_prompt_b, 30 + i) for i in range(4)]
                b0_toks, b0_meta = f_b0.result()
                b1_res = [f.result() for f in f_b1s]

            self.assertIsNone(b0_meta["error"])
            self.assertEqual(b0_meta["finish_reason"], "stop")
            self.assertEqual(len(b0_toks), 60)
            # Bank-0 tokens are strictly in 8000..8999 (plus EOS), zero bleed from Bank 1 (3000..5999)!
            self.assertTrue(all((8000 <= t < 9000) or t == EOS_ID for t in b0_toks))
            for toks, meta in b1_res:
                self.assertIsNone(meta["error"])
                self.assertTrue(all((3000 <= t < 6000) or t == EOS_ID for t in toks))

            # Verify true 2:1 interleaving in the overlap window between B0_STEP and B1_BATCH!
            overlap_ops = [op for op, _ in w.exec_trace if op in ("B0_STEP", "B1_BATCH", "B1_MIXED")]
            first_b1 = next(i for i, op in enumerate(overlap_ops) if op.startswith("B1_"))
            last_b0 = max(i for i, op in enumerate(overlap_ops) if op == "B0_STEP")
            window = overlap_ops[first_b1 : last_b0 + 1]
            # Count runs of B0_STEP strictly between two B1 steps -> must be 2 (fg_steps=2, bg_steps=1)!
            b0_runs_between_b1: List[int] = []
            cur_run = 0
            saw_b1 = False
            for op in window:
                if op == "B0_STEP":
                    if saw_b1:
                        cur_run += 1
                else:
                    if saw_b1 and cur_run > 0:
                        b0_runs_between_b1.append(cur_run)
                    saw_b1 = True
                    cur_run = 0
            self.assertTrue(len(b0_runs_between_b1) >= 2, f"Expected overlap 2:1 runs, got trace={overlap_ops}")
            self.assertTrue(all(r == 2 for r in b0_runs_between_b1), f"Expected exact 2:1 runs, got {b0_runs_between_b1}")
            db_st = sched.snapshot_stats()
            self.assertGreater(db_st["total_bank_switches"], 2)
            self.assertGreater(db_st["total_concurrent_decode_steps"], 2)
        finally:
            sched.close()

    def test_3_multi_turn_prefix_cache_and_lru_slot_eviction(self) -> None:
        """Multi-turn Bank-1 subagents get exact VRAM prefix hits; 9th subagent evicts LRU idle slot cleanly."""
        w = ElasticMockWorker(step_sleep_s=0.001)
        sched = srv.ElasticDualBankScheduler(
            w, max_slots=8, total_context=524288, init_ring=8192,
            idle_reclaim_s=60.0, coalesce_ms=0.0,
        )
        try:
            turn1_kv: Dict[int, List[int]] = {}
            for i in range(8):
                prompt = [1004, 500 + i] + [100 + i] * 60
                toks, meta = collect_stream(sched.submit_stream(
                    bank=1, priority=10, prompt_ids=prompt, max_tokens=10,
                    eos_id=EOS_ID, temperature=0.0, top_p=1.0, seed=i + 1,
                ))
                self.assertIsNone(meta["error"])
                # Remember: EOS is NOT fed into KV, so KV holds prompt + toks[:-1]!
                turn1_kv[i] = prompt + toks[:-1]

            # Touch slots 1..7 with Turn-2 so slot 0 becomes strict LRU!
            w.prefill_slot_calls.clear()
            for i in range(1, 8):
                delta = [700 + i] * 12
                p2 = turn1_kv[i] + delta
                toks2, meta2 = collect_stream(sched.submit_stream(
                    bank=1, priority=10, prompt_ids=p2, max_tokens=6,
                    eos_id=EOS_ID, temperature=0.0, top_p=1.0, seed=i + 1,
                ))
                self.assertIsNone(meta2["error"])
                self.assertEqual(meta2["cached_n"], len(turn1_kv[i]))
                turn1_kv[i] = p2 + toks2[:-1]

            # Verify all 7 Turn-2 calls were append=True with exact delta length 12!
            self.assertEqual(len(w.prefill_slot_calls), 7)
            for _sl, app, dlen in w.prefill_slot_calls:
                self.assertTrue(app)
                self.assertEqual(dlen, 12)
            self.assertEqual(sched.snapshot_elastic_stats()["prefix_cache_hits"], 7)

            # Now submit a 9th completely new subagent -> must evict LRU slot 0 without touching slots 1..7!
            w.prefill_slot_calls.clear()
            p9 = [1003, 9999] + [88] * 40
            _, m9 = collect_stream(sched.submit_stream(
                bank=1, priority=10, prompt_ids=p9, max_tokens=6,
                eos_id=EOS_ID, temperature=0.0, top_p=1.0, seed=99,
            ))
            self.assertIsNone(m9["error"])
            self.assertEqual(m9["cached_n"], 0)
            self.assertEqual(w.prefill_slot_calls[0][0], 0)  # LRU slot 0 reused!

            # Slot 7's Turn-3 MUST still hit VRAM prefix cache!
            p7_t3 = turn1_kv[7] + [777] * 8
            _, m7_t3 = collect_stream(sched.submit_stream(
                bank=1, priority=10, prompt_ids=p7_t3, max_tokens=6,
                eos_id=EOS_ID, temperature=0.0, top_p=1.0, seed=8,
            ))
            self.assertIsNone(m7_t3["error"])
            self.assertEqual(m7_t3["cached_n"], len(turn1_kv[7]))
        finally:
            sched.close()

    def test_4_idle_scale_down_promote_vram_and_http_health_models_telemetry(self) -> None:
        """Idle timeout scales 8 -> 0 + PROMOTE_VRAM; /health, /v1/models (kv_pool_tokens & worker_lanes), /metrics."""
        w = ElasticMockWorker(
            max_context=786432, kv_init_context=524288,
            elastic_max_slots=8, elastic_total_context=524288, elastic_init_ring=8192,
            step_sleep_s=0.001,
        )
        handler_cls = srv.make_handler(
            DummyCodec(), w, "inkling-2-test", 0.9,
            dual_bank_concurrency=True,
            cb_coalesce_ms=8.0,
            elastic_bank1_max_slots=8,
            elastic_bank1_total_context=524288,
            elastic_bank1_init_ring=8192,
            elastic_bank1_idle_reclaim_s=0.18,
        )
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = httpd.server_address[1]
        t_srv = threading.Thread(target=httpd.serve_forever, daemon=True)
        t_srv.start()

        def _get(path: str) -> Tuple[int, str]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
            try:
                conn.request("GET", path)
                resp = conn.getresponse()
                return resp.status, resp.read().decode("utf-8")
            finally:
                conn.close()

        try:
            # 1) Check /v1/models -> kv_pool_tokens == 524288 + 524288 == 1048576 & worker_lanes == 8!
            code, body = _get("/v1/models")
            self.assertEqual(code, 200)
            m_obj = json.loads(body)
            self.assertEqual(m_obj["kv_pool_tokens"], 1048576)
            self.assertEqual(m_obj["worker_lanes"], 8)
            self.assertEqual(m_obj["data"][0]["kv_pool_tokens"], 1048576)
            self.assertEqual(m_obj["data"][0]["worker_lanes"], 8)

            # Check /metrics matches kv_pool_tokens == 1048576
            code_m, body_m = _get("/metrics")
            self.assertEqual(code_m, 200)
            self.assertIn("fne:kv_pool_tokens", body_m)
            self.assertIn(" 1048576\n", body_m)

            # 2) Scale up to 8 concurrent Bank-1 slots
            sched = handler_cls.dual_bank_scheduler
            self.assertIsInstance(sched, srv.ElasticDualBankScheduler)

            def _run(i: int):
                return collect_stream(sched.submit_stream(
                    bank=1, priority=10, prompt_ids=[1005, i] + [20 + i] * 60,
                    max_tokens=8, eos_id=EOS_ID, temperature=0.5, top_p=0.95, seed=i,
                ))

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                for toks, meta in [f.result() for f in [ex.submit(_run, i) for i in range(8)]]:
                    self.assertIsNone(meta["error"])

            # Immediately check /health shows 8 allocated slots & evicted VRAM
            code_h1, body_h1 = _get("/health")
            self.assertEqual(code_h1, 200)
            h1 = json.loads(body_h1)
            eb1_1 = h1["elastic_bank1"]
            self.assertEqual(eb1_1["allocated_slots"], 8)
            self.assertEqual(eb1_1["scale_ups"], 8)
            self.assertGreater(eb1_1["vram_evicted_gib"], 2.0)

            # 3) Wait for automatic idle reclaim (0.18s) -> 8 -> 0 + PROMOTE_VRAM!
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if sched.snapshot_elastic_stats()["allocated_slots"] == 0:
                    break
                time.sleep(0.02)

            code_h2, body_h2 = _get("/health")
            self.assertEqual(code_h2, 200)
            eb1_2 = json.loads(body_h2)["elastic_bank1"]
            self.assertEqual(eb1_2["allocated_slots"], 0)
            self.assertEqual(eb1_2["active_slots"], 0)
            self.assertEqual(eb1_2["total_ring_tokens"], 0)
            self.assertEqual(eb1_2["max_total_context"], 524288)
            self.assertEqual(eb1_2["scale_ups"], 8)
            self.assertEqual(eb1_2["scale_downs"], 8)
            self.assertGreater(eb1_2["vram_evicted_gib"], 2.0)
            self.assertAlmostEqual(eb1_2["vram_promoted_gib"], eb1_2["vram_evicted_gib"], places=3)
            self.assertEqual(w.reclaim_all_calls, 1)
            self.assertEqual(w.vram_experts_cur, w.vram_experts_max)
            for k in (
                "allocated_slots", "active_slots", "total_ring_tokens", "max_total_context",
                "scale_ups", "scale_downs", "vram_evicted_gib", "vram_promoted_gib",
                "prefill_fork_calls", "step_mixed_calls",
                "disk_kv_dir", "disk_kv_files", "disk_kv_gib", "disk_saves",
                "disk_revivals", "disk_revived_tokens", "disk_stale_pruned",
            ):
                self.assertIn(k, eb1_2)
        finally:
            httpd.shutdown()
            if handler_cls.dual_bank_scheduler is not None:
                handler_cls.dual_bank_scheduler.close()
            httpd.server_close()

    def test_5_disk_kv_save_graceful_shutdown_and_restart_revival(self) -> None:
        """Turn save + graceful shutdown flush + full restart -> automatic disk revival (delta-only prefill!)."""
        with tempfile.TemporaryDirectory(prefix="inkd_b1_restart_") as kv_dir:
            # --- Server Run 1 ---
            w1 = ElasticMockWorker(step_sleep_s=0.001)
            s1 = srv.ElasticDualBankScheduler(
                w1, max_slots=8, total_context=524288, init_ring=8192,
                idle_reclaim_s=60.0, coalesce_ms=0.0,
                disk_kv_dir=kv_dir, disk_kv_max_gib=12.0,
            )
            prompt_t1 = [1006] + [100 + (i % 73) for i in range(600)]  # pos >= 512!
            toks1, meta1 = collect_stream(s1.submit_stream(
                bank=1, priority=10, prompt_ids=prompt_t1, max_tokens=10,
                eos_id=EOS_ID, temperature=0.0, top_p=1.0, seed=11,
            ))
            self.assertIsNone(meta1["error"])
            self.assertEqual(meta1["finish_reason"], "stop")
            turn1_kv_tokens = prompt_t1 + toks1[:-1]
            self.assertGreaterEqual(len(turn1_kv_tokens), 512)

            st1 = s1.snapshot_elastic_stats()
            self.assertEqual(st1["disk_saves"], 1)
            self.assertEqual(st1["disk_kv_files"], 1)

            # Simulate graceful shutdown (SIGTERM -> close() flushes any dirty slots!)
            # Also mark slot dirty to verify close() flushes dirty slots on shutdown
            with s1._cond:
                s1._b1_dirty[0] = True
            s1.close()
            self.assertGreaterEqual(len(w1.save_slot_calls), 2)

            # Verify .kvbin exists and no leftover .tmp files exist
            files = os.listdir(kv_dir)
            self.assertEqual(len([f for f in files if f.endswith(".kvbin")]), 1)
            self.assertEqual(len([f for f in files if ".tmp" in f]), 0)

            # --- Server Run 2 (fresh worker with 0 VRAM slots!) ---
            w2 = ElasticMockWorker(step_sleep_s=0.001)
            s2 = srv.ElasticDualBankScheduler(
                w2, max_slots=8, total_context=524288, init_ring=8192,
                idle_reclaim_s=60.0, coalesce_ms=0.0,
                disk_kv_dir=kv_dir, disk_kv_max_gib=12.0,
            )
            try:
                # Zero boot VRAM cost: 0 allocated slots, 1 indexed file!
                st2_boot = s2.snapshot_elastic_stats()
                self.assertEqual(st2_boot["allocated_slots"], 0)
                self.assertEqual(st2_boot["disk_kv_files"], 1)
                self.assertEqual(st2_boot["disk_stale_pruned"], 0)

                # Turn 2 arrives -> automatic LOAD_SLOT_KV revival + ONLY delta tokens prefilled!
                delta_t2 = [888, 889, 890, 891, 892, 893, 894, 895]
                prompt_t2 = turn1_kv_tokens + delta_t2
                toks2, meta2 = collect_stream(s2.submit_stream(
                    bank=1, priority=10, prompt_ids=prompt_t2, max_tokens=10,
                    eos_id=EOS_ID, temperature=0.0, top_p=1.0, seed=11,
                ))
                self.assertIsNone(meta2["error"])
                self.assertEqual(meta2["finish_reason"], "stop")
                self.assertEqual(meta2["cached_n"], len(turn1_kv_tokens))
                self.assertEqual(len(w2.load_slot_calls), 1)
                self.assertEqual(w2.load_slot_calls[0][2], "ok")
                # Assert ONLY delta_t2 (8 tokens) was prefilled with append=True!
                self.assertEqual(len(w2.prefill_slot_calls), 1)
                self.assertEqual(w2.prefill_slot_calls[0][1], True)
                self.assertEqual(w2.prefill_slot_calls[0][2], len(delta_t2))

                st2_after = s2.snapshot_elastic_stats()
                self.assertEqual(st2_after["disk_revivals"], 1)
                self.assertEqual(st2_after["disk_revived_tokens"], len(turn1_kv_tokens))
            finally:
                s2.close()

    def test_6_idle_scale_down_disk_save_promote_and_subagent_return_revival(self) -> None:
        """Idle scale-down (K -> 0) saves to disk + PROMOTE_VRAM -> returning subagent revives from disk!"""
        with tempfile.TemporaryDirectory(prefix="inkd_b1_idle_") as kv_dir:
            w = ElasticMockWorker(step_sleep_s=0.001)
            sched = srv.ElasticDualBankScheduler(
                w, max_slots=8, total_context=524288, init_ring=8192,
                idle_reclaim_s=0.15, coalesce_ms=0.0,
                disk_kv_dir=kv_dir, disk_kv_max_gib=12.0,
            )
            try:
                p1 = [1005] + [33 + (i % 41) for i in range(550)]
                toks1, m1 = collect_stream(sched.submit_stream(
                    bank=1, priority=10, prompt_ids=p1, max_tokens=8,
                    eos_id=EOS_ID, temperature=0.0, top_p=1.0, seed=5,
                ))
                self.assertIsNone(m1["error"])
                t1_kv = p1 + toks1[:-1]

                # Mark dirty again to ensure idle reclaim flushes dirty state BEFORE freeing VRAM
                with sched._cond:
                    sched._b1_dirty[0] = True
                saves_before = len(w.save_slot_calls)

                # Wait for automatic idle scale-down (1 -> 0) + PROMOTE_VRAM
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    if sched.snapshot_elastic_stats()["allocated_slots"] == 0:
                        break
                    time.sleep(0.02)

                st_idle = sched.snapshot_elastic_stats()
                self.assertEqual(st_idle["allocated_slots"], 0)
                self.assertGreater(len(w.save_slot_calls), saves_before)
                self.assertEqual(w.vram_experts_cur, w.vram_experts_max)
                self.assertGreater(st_idle["vram_promoted_gib"], 0.0)

                # Now subagent returns with Turn 2 -> automatic disk revival!
                w.prefill_slot_calls.clear()
                delta = [601, 602, 603, 604, 605]
                _, m2 = collect_stream(sched.submit_stream(
                    bank=1, priority=10, prompt_ids=t1_kv + delta, max_tokens=8,
                    eos_id=EOS_ID, temperature=0.0, top_p=1.0, seed=5,
                ))
                self.assertIsNone(m2["error"])
                self.assertEqual(m2["cached_n"], len(t1_kv))
                self.assertEqual(w.prefill_slot_calls[0][1], True)
                self.assertEqual(w.prefill_slot_calls[0][2], len(delta))
                st_ret = sched.snapshot_elastic_stats()
                self.assertEqual(st_ret["disk_revivals"], 1)
                self.assertEqual(st_ret["disk_revived_tokens"], len(t1_kv))
            finally:
                sched.close()

    def test_7_fingerprint_mismatch_stale_kv_pruned_safely(self) -> None:
        """Stale r24 adapter / wrong model / truncated .kvbin pruned safely on boot, reload, and ERR_STALE_KV."""
        with tempfile.TemporaryDirectory(prefix="inkd_b1_stale_") as kv_dir:
            old_tokens = [1005] + [77] * 550
            # 1) Wrong adapter_fingerprint (e.g. r24 vs r25)
            p_old_ad = os.path.join(kv_dir, "old_r24.kvbin")
            write_fake_kvbin(p_old_ad, old_tokens, DEFAULT_MODEL_FP, adapter_fp=0x2424242424242424)
            # 2) Wrong model_fingerprint
            p_old_mod = os.path.join(kv_dir, "old_model.kvbin")
            write_fake_kvbin(p_old_mod, old_tokens, model_fp=0x9999999999999999, adapter_fp=0x2525252525252525)
            # 3) Truncated/corrupt snapshot + stray .tmp
            p_trunc = os.path.join(kv_dir, "corrupt.kvbin")
            write_fake_kvbin(p_trunc, old_tokens, DEFAULT_MODEL_FP, adapter_fp=0x2525252525252525, truncate=True)
            p_tmp = os.path.join(kv_dir, "half_written.kvbin.tmp.123")
            with open(p_tmp, "wb") as fp:
                fp.write(b"partial")

            w = ElasticMockWorker(
                model_fp=DEFAULT_MODEL_FP,
                adapter_fp=0x2525252525252525,  # upgraded r25!
                step_sleep_s=0.001,
            )
            sched = srv.ElasticDualBankScheduler(
                w, max_slots=8, total_context=524288, init_ring=8192,
                idle_reclaim_s=60.0, coalesce_ms=0.0,
                disk_kv_dir=kv_dir, disk_kv_max_gib=12.0,
            )
            try:
                st = sched.snapshot_elastic_stats()
                self.assertEqual(st["disk_kv_files"], 0)
                self.assertEqual(st["disk_stale_pruned"], 3)
                self.assertFalse(os.path.exists(p_old_ad))
                self.assertFalse(os.path.exists(p_old_mod))
                self.assertFalse(os.path.exists(p_trunc))
                self.assertFalse(os.path.exists(p_tmp))

                # Incoming Turn-2 safely cold-prefills the whole prompt without error
                p_t2 = old_tokens + [901, 902, 903]
                _, m2 = collect_stream(sched.submit_stream(
                    bank=1, priority=10, prompt_ids=p_t2, max_tokens=8,
                    eos_id=EOS_ID, temperature=0.0, top_p=1.0, seed=1,
                ))
                self.assertIsNone(m2["error"])
                self.assertEqual(m2["cached_n"], 0)
                self.assertEqual(sched.snapshot_elastic_stats()["disk_kv_files"], 1)

                # Now simulate live /v1/reload_adapter -> on_adapter_reloaded() prunes old-adapter disk KV!
                with sched.exclusive_session(drain_active=True):
                    w.reload_adapter("/tmp/r26.safetensors")
                    sched.on_adapter_reloaded()
                st_reloaded = sched.snapshot_elastic_stats()
                self.assertEqual(st_reloaded["disk_kv_files"], 0)
                self.assertEqual(st_reloaded["disk_stale_pruned"], 4)

                # Also verify runtime ERR_STALE_KV on LOAD_SLOT_KV falls back to clean cold prefill!
                t_valid = [1004] + [66] * 540
                toks_v, _ = collect_stream(sched.submit_stream(
                    bank=1, priority=10, prompt_ids=t_valid, max_tokens=6,
                    eos_id=EOS_ID, temperature=0.0, top_p=1.0, seed=2,
                ))
                kv_v = t_valid + toks_v[:-1]
                # Drop VRAM cache manually & force worker to reply ERR_STALE_KV
                with sched._cond:
                    sched._b1_cache[0] = []
                w.force_load_stale = True
                w.prefill_slot_calls.clear()
                _, m_fb = collect_stream(sched.submit_stream(
                    bank=1, priority=10, prompt_ids=kv_v + [1, 2, 3], max_tokens=6,
                    eos_id=EOS_ID, temperature=0.0, top_p=1.0, seed=2,
                ))
                self.assertIsNone(m_fb["error"])
                self.assertEqual(m_fb["cached_n"], 0)
                self.assertEqual(w.prefill_slot_calls[0][1], False)  # clean cold prefill!
                self.assertGreaterEqual(sched.snapshot_elastic_stats()["disk_stale_pruned"], 5)
            finally:
                sched.close()

    def test_8_disk_kv_max_gib_strict_lru_cap(self) -> None:
        """elastic_bank1_kv_max_gib strictly evicts oldest .kvbin files so total disk usage never exceeds cap."""
        with tempfile.TemporaryDirectory(prefix="inkd_b1_lru_") as kv_dir:
            # Each file: 112 + 520*4 + 100000 = 102,192 B (~100 KiB). Set cap to 250 KiB -> max 2 files!
            cap_bytes = 250_000
            cap_gib = cap_bytes / float(1 << 30)
            store = srv.Bank1DiskKvStore(
                kv_dir, max_gib=cap_gib, model_fp=DEFAULT_MODEL_FP, adapter_fp=DEFAULT_ADAPTER_FP,
            )
            paths: List[str] = []
            for i in range(5):
                p = store.path_for_session(f"subagent_{i}")
                toks = [100 + i] * 520
                fbytes = write_fake_kvbin(
                    p, toks, DEFAULT_MODEL_FP, DEFAULT_ADAPTER_FP, extra_payload_bytes=100_000,
                )
                # Explicit monotonic mtime spacing so LRU ordering is deterministic
                mt = 1_700_000_000.0 + i * 10.0
                os.utime(p, (mt, mt))
                store.record_saved(p, toks, fbytes, f"subagent_{i}")
                paths.append(p)
                cur_bytes = sum(os.path.getsize(os.path.join(kv_dir, f)) for f in os.listdir(kv_dir))
                self.assertLessEqual(cur_bytes, cap_bytes)

            remaining = sorted(os.listdir(kv_dir))
            self.assertEqual(len(remaining), 2)
            # Only the 2 newest (subagent_3 & subagent_4) survived!
            self.assertEqual(remaining, ["subagent_3.kvbin", "subagent_4.kvbin"])
            self.assertEqual(store.snapshot_stats()["disk_kv_files"], 2)
            self.assertEqual(store.snapshot_stats()["disk_saves"], 5)

    def test_9_worker_client_real_wire_protocol_and_disabled_legacy_guardrail(self) -> None:
        """Real subprocess WorkerClient parses elastic READY + commands; max_slots=0 preserves legacy DualBankScheduler."""
        stub_elastic = r"""
import sys
print("READY 786432 1 524288 8 8192 1122334455667788:aabbccddeeff0011 524288", flush=True)
for raw in sys.stdin:
    ln = raw.strip()
    if ln == "QUIT":
        break
    elif ln == "KV_FINGERPRINT":
        print("OK_FINGERPRINT 1122334455667788 aabbccddeeff0011", flush=True)
    elif ln.startswith("PROMOTE_VRAM"):
        print("OK_PROMOTE 1073741824 2147483648 7961 0", flush=True)
    elif ln.startswith("ELASTIC_ALLOC_SLOT "):
        p = ln.split()
        print(f"OK_ELASTIC_ALLOC {p[1]} {p[2]} 1 {p[2]} 536870912 7800", flush=True)
    elif ln.startswith("ELASTIC_FREE_SLOT "):
        p = ln.split()
        print(f"OK_ELASTIC_FREE {p[1]} 0 0 268435456 7900", flush=True)
    elif ln == "ELASTIC_RECLAIM_ALL":
        print("OK_ELASTIC_RECLAIM 2 1073741824 7961 0", flush=True)
    elif ln == "ELASTIC_STATUS":
        print("OK_ELASTIC_STATUS 2 16384 524288 2 0 536870912 0 7800 8192,8192,0,0,0,0,0,0", flush=True)
    elif ln.startswith("SAVE_SLOT_KV "):
        p = ln.split()
        print(f"OK_SAVE_SLOT_KV {p[1]} 600 165000000 42.50", flush=True)
    elif ln.startswith("LOAD_SLOT_KV "):
        p = ln.split()
        if "stale" in p[3]:
            print("ERR_STALE_KV adapter_fingerprint_mismatch", flush=True)
        else:
            print(f"OK_LOAD_SLOT_KV {p[1]} 600 8192 165000000 35.20", flush=True)
"""
        wc = srv.WorkerClient([sys.executable, "-u", "-c", stub_elastic])
        try:
            self.assertEqual(wc.max_context, 786432)
            self.assertEqual(wc.num_slots, 1)
            self.assertEqual(wc.scratch_context, 524288)
            self.assertEqual(wc.elastic_bank1_max_slots, 8)
            self.assertEqual(wc.elastic_bank1_total_context, 524288)
            self.assertEqual(wc.elastic_bank1_init_ring, 8192)
            self.assertEqual(wc.model_fingerprint, 0x1122334455667788)
            self.assertEqual(wc.adapter_fingerprint, 0xAABBCCDDEEFF0011)
            self.assertEqual(wc.kv_init_context, 524288)

            self.assertEqual(wc.get_kv_fingerprint(), (0x1122334455667788, 0xAABBCCDDEEFF0011))
            pr = wc.promote_vram(0)
            self.assertEqual(pr["promoted_bytes"], 1073741824)
            self.assertEqual(pr["vram_experts"], 7961)

            with wc.lock:
                al = wc._elastic_alloc_slot_unlocked(0, 16384)
                self.assertEqual(al["slot"], 0)
                self.assertEqual(al["ring"], 16384)
                self.assertEqual(al["allocated_slots"], 1)
                self.assertEqual(al["total_ring_tokens"], 16384)
                self.assertEqual(al["evicted_bytes"], 536870912)
                fr = wc._elastic_free_slot_unlocked(0, promote=True)
                self.assertEqual(fr["promoted_bytes"], 268435456)
                rc = wc._elastic_reclaim_all_unlocked()
                self.assertEqual(rc["freed_slots"], 2)
                self.assertEqual(rc["vram_experts"], 7961)
                es = wc._elastic_status_unlocked()
                self.assertEqual(es["allocated_slots"], 2)
                self.assertEqual(es["total_ring_tokens"], 16384)
                self.assertEqual(es["slot_rings"], [8192, 8192, 0, 0, 0, 0, 0, 0])
                sv = wc._save_slot_kv_unlocked(0, "/tmp/test.kvbin")
                self.assertEqual(sv["pos"], 600)
                ld_ok = wc._load_slot_kv_unlocked(0, "/tmp/test.kvbin", min_ring=8192)
                self.assertEqual(ld_ok["status"], "ok")
                self.assertEqual(ld_ok["pos"], 600)
                self.assertEqual(ld_ok["ring"], 8192)
                ld_st = wc._load_slot_kv_unlocked(0, "/tmp/stale.kvbin", min_ring=8192)
                self.assertEqual(ld_st["status"], "stale")
                self.assertIn("adapter_fingerprint_mismatch", ld_st["reason"])
        finally:
            wc.close()

        # Legacy guardrail: 3-field READY (--elastic-bank1-max-slots 0) uses legacy DualBankScheduler!
        stub_legacy = r"""
import sys
print("READY 786432 1 262144", flush=True)
for raw in sys.stdin:
    if raw.strip() == "QUIT":
        break
"""
        wc_leg = srv.WorkerClient([sys.executable, "-u", "-c", stub_legacy])
        try:
            self.assertEqual(wc_leg.elastic_bank1_max_slots, 0)
            self.assertEqual(wc_leg.scratch_context, 262144)
            h_cls = srv.make_handler(
                DummyCodec(), wc_leg, "inkling-legacy", 0.9,
                dual_bank_concurrency=True, elastic_bank1_max_slots=0,
            )
            self.assertIsInstance(h_cls.dual_bank_scheduler, srv.DualBankScheduler)
            self.assertNotIsInstance(h_cls.dual_bank_scheduler, srv.ElasticDualBankScheduler)
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), h_cls)
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                conn.request("GET", "/health")
                h_obj = json.loads(conn.getresponse().read().decode("utf-8"))
                conn.close()
                self.assertNotIn("elastic_bank1", h_obj)

                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                conn.request("GET", "/v1/models")
                m_obj = json.loads(conn.getresponse().read().decode("utf-8"))
                conn.close()
                self.assertNotIn("worker_lanes", m_obj)
                self.assertEqual(m_obj["kv_pool_tokens"], 786432 + 262144)
            finally:
                httpd.shutdown()
                if h_cls.dual_bank_scheduler is not None:
                    h_cls.dual_bank_scheduler.close()
                httpd.server_close()
        finally:
            wc_leg.close()


if __name__ == "__main__":
    unittest.main()
