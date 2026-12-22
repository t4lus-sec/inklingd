#!/usr/bin/env python3
"""Unit test for ContinuousBatchScheduler, PREFILL_MULTI, multi-turn prefix affinity,
and backward-compatible /v1/rl_rollout_batch + /v1/batch_completions + /v1/reload_adapter."""
from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkd_openai_server as srv  # noqa: E402


class FakeTokenizer:
    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return " ".join(f"t{i}" for i in ids)


class FakeCodec:
    def __init__(self) -> None:
        self.tok = FakeTokenizer()
        self.eos_id = 999
        self.special_by_id = {
            990: "<|message_model|>",
            991: "<|content_text|>",
            998: "<|end_message|>",
            999: "<|content_model_end_sampling|>",
        }

    def render_prompt_ids(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        reasoning_effort: float = 0.9,
    ) -> List[int]:
        out: List[int] = [100]
        for m in messages:
            txt = str(m.get("content") or "")
            for ch in txt.encode("utf-8"):
                out.append(200 + int(ch))
            out.append(101)
        return out


class StatefulMockWorker:
    """Deterministic multi-slot mock worker mirroring inkd_worker's exact KV/pos/prefix semantics."""

    def __init__(self, num_slots: int = 8, max_context: int = 4096, step_delay_s: float = 0.008) -> None:
        self.lock = threading.Lock()
        self.num_slots = num_slots
        self.max_context = max_context
        self.step_delay_s = step_delay_s
        self.adapter_path = ""
        self.adapter_rank = 0

        self.slot_tokens: List[List[int]] = [[] for _ in range(num_slots)]
        self.slot_emit_limit: List[int] = [4 for _ in range(num_slots)]
        self.slot_emitted_so_far: List[int] = [0 for _ in range(num_slots)]

        # Observability logs
        self.prefill_multi_calls: List[List[Dict[str, Any]]] = []
        self.prefill_slot_calls: List[Dict[str, Any]] = []
        self.step_batch_calls: List[List[int]] = []
        self.generate_batch_calls: List[Dict[str, Any]] = []
        self.reload_calls: List[str] = []
        self.generate_stream_calls: int = 0

    def _next_token_for(self, slot: int, emitted_idx: int) -> int:
        # Encode desired target length in prompt[0] if 1000 <= prompt[0] < 1100, else default 4.
        # Format of sequence: [991 (<|content_text|>), body..., 998 (<|end_message|>), 999 (EOS)]
        target_len = self.slot_emit_limit[slot]
        if emitted_idx == 0:
            return 991
        if emitted_idx >= target_len - 1:
            return 999
        if emitted_idx == target_len - 2:
            return 998
        base = (self.slot_tokens[slot][1] if len(self.slot_tokens[slot]) > 1 else 10) % 50
        return 500 + base * 10 + emitted_idx

    def _apply_prefill_one(self, slot: int, token_ids: List[int], append: bool) -> Dict[str, Any]:
        assert 0 <= slot < self.num_slots
        assert len(token_ids) > 0
        if not append:
            self.slot_tokens[slot] = list(token_ids)
        else:
            assert len(self.slot_tokens[slot]) > 0, "append=True on empty slot!"
            self.slot_tokens[slot].extend(token_ids)
        # Extract target decode length from prompt[0] if tagged (1000 + L)
        p0 = self.slot_tokens[slot][0]
        self.slot_emit_limit[slot] = (p0 - 1000) if (1000 < p0 < 1100) else 5
        self.slot_emitted_so_far[slot] = 1
        ft = self._next_token_for(slot, 0)
        return {
            "slot": slot,
            "pos": len(self.slot_tokens[slot]),
            "first_token_id": ft,
            "logprob": -0.125,
            "prefill_ms": 1.5,
        }

    def _prefill_slot_unlocked(
        self,
        slot: int,
        token_ids: List[int],
        append: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
    ) -> Dict[str, Any]:
        self.prefill_slot_calls.append({"slot": slot, "append": append, "len": len(token_ids)})
        return self._apply_prefill_one(slot, token_ids, append)

    def _prefill_multi_unlocked(self, items: List[Dict[str, Any]]) -> Tuple[float, List[Dict[str, Any]]]:
        time.sleep(self.step_delay_s)
        self.prefill_multi_calls.append(
            [{"slot": it["slot"], "append": bool(it["append"]), "len": len(it["token_ids"])} for it in items]
        )
        out = [self._apply_prefill_one(int(it["slot"]), list(it["token_ids"]), bool(it["append"])) for it in items]
        return 2.0, out

    def _step_batch_unlocked(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        time.sleep(self.step_delay_s)
        self.step_batch_calls.append([int(it["slot"]) for it in items])
        out: List[Dict[str, Any]] = []
        for it in items:
            sl = int(it["slot"])
            fed_tok = int(it["token_id"])
            self.slot_tokens[sl].append(fed_tok)
            idx = self.slot_emitted_so_far[sl]
            nt = self._next_token_for(sl, idx)
            self.slot_emitted_so_far[sl] += 1
            out.append({"slot": sl, "next_token_id": nt, "logprob": -0.25})
        return out

    def reload_adapter(self, adapter_path: str) -> Dict[str, Any]:
        with self.lock:
            self.reload_calls.append(adapter_path)
            self.adapter_path = adapter_path
            self.adapter_rank = 32 if adapter_path else 0
            for s in range(self.num_slots):
                self.slot_tokens[s] = []
            return {
                "status": "ok",
                "adapter_path": adapter_path,
                "rank": self.adapter_rank,
                "reload_ms": 1.2,
                "kv_cache_cleared": True,
            }

    def generate_batch(
        self,
        prompt_ids: List[int],
        G: int,
        max_tokens: int,
        eos_id: int,
        temperature: float,
        top_p: float,
        seeds: List[int],
    ) -> Dict[str, Any]:
        with self.lock:
            self.generate_batch_calls.append({"G": G, "prompt_len": len(prompt_ids), "seeds": list(seeds)})
            slots_out = []
            for b in range(G):
                tids = [991, 600 + b, 998, eos_id][:max_tokens]
                lps = [-0.1 * (i + 1) for i in range(len(tids))]
                slots_out.append({
                    "slot": b,
                    "finish_reason": "stop" if tids[-1] == eos_id else "length",
                    "token_ids": tids,
                    "logprobs": lps,
                })
            return {
                "prompt_tokens": len(prompt_ids),
                "cached_prompt_tokens": 0,
                "delta_prompt_tokens": len(prompt_ids),
                "prefill_ms": 3.0,
                "fork_ms": 0.4,
                "decode_ms": 5.0,
                "agg_tok_s": 800.0,
                "ms_per_step": 1.25,
                "vram_hit_pct": 95.0,
                "avg_cold_misses_per_layer": 0.2,
                "avg_active_slots": float(G),
                "slots": slots_out,
            }

    def generate_stream(
        self,
        prompt_ids: List[int],
        max_tokens: int,
        eos_id: int,
        temperature: float,
        top_p: float,
        seed: int,
    ):
        self.generate_stream_calls += 1
        yield ("PREFILL", len(prompt_ids), 0, 1.0)
        for tid in [991, 700, 998, eos_id][:max_tokens]:
            yield ("TOK", [tid])
        yield ("DONE", "stop", min(4, max_tokens), 2.0, 0)


def _http_post_json(url: str, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _http_post_sse(url: str, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    chunks: List[Dict[str, Any]] = []
    with urllib.request.urlopen(req, timeout=15) as resp:
        for raw_ln in resp:
            ln = raw_ln.decode("utf-8").strip()
            if ln.startswith("data: "):
                body = ln[6:]
                if body == "[DONE]":
                    break
                chunks.append(json.loads(body))
    return chunks


def _http_get_json(url: str) -> Tuple[int, Dict[str, Any]]:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class TestContinuousBatchingServer(unittest.TestCase):
    def setUp(self) -> None:
        self.codec = FakeCodec()
        self.worker = StatefulMockWorker(num_slots=8, max_context=4096, step_delay_s=0.008)
        self.handler_cls = srv.make_handler(
            self.codec,
            self.worker,
            "inkling-test",
            default_effort=0.5,
            continuous_batching=True,
            cb_coalesce_ms=25.0,
        )
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self.handler_cls)
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.srv_thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.srv_thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        if self.handler_cls.cb_scheduler is not None:
            self.handler_cls.cb_scheduler.close()
        self.srv_thread.join(timeout=5)

    def test_a_concurrent_staggered_continuous_refill_and_sse(self) -> None:
        """12 concurrent requests with staggered lengths keep 8 active_slots full via immediate refill."""
        # Staggered target lengths: short ones (3, 4, 5) finish early so requests 8..11 refill immediately!
        target_lens = [3, 5, 7, 10, 4, 6, 8, 12, 4, 6, 5, 8]

        def run_one(idx: int) -> Dict[str, Any]:
            prompt = [1000 + target_lens[idx], 10 + idx, 20 + idx, 30 + idx]
            if idx % 3 == 0:
                chunks = _http_post_sse(
                    f"{self.base_url}/v1/chat/completions",
                    {
                        "prompt_token_ids": prompt,
                        "max_tokens": 32,
                        "stream": True,
                        "return_token_ids": True,
                        "seed": 100 + idx,
                    },
                )
                last = chunks[-1]
                return {
                    "idx": idx,
                    "completion_token_ids": last["completion_token_ids"],
                    "finish_reason": last["choices"][0]["finish_reason"],
                    "cached": last["inkd_timing"]["cached_prompt_tokens"],
                }
            status, body = _http_post_json(
                f"{self.base_url}/v1/chat/completions",
                {
                    "prompt_token_ids": prompt,
                    "max_tokens": 32,
                    "stream": False,
                    "return_token_ids": True,
                    "seed": 100 + idx,
                },
            )
            self.assertEqual(status, 200)
            return {
                "idx": idx,
                "completion_token_ids": body["completion_token_ids"],
                "finish_reason": body["choices"][0]["finish_reason"],
                "cached": body["inkd_timing"]["cached_prompt_tokens"],
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            results = list(ex.map(run_one, range(len(target_lens))))

        # 1. Every request emitted exact expected length + EOS with zero cross-request bleed!
        for idx, res in enumerate(results):
            tids = res["completion_token_ids"]
            self.assertEqual(len(tids), target_lens[idx], f"req {idx} wrong length: {tids}")
            self.assertEqual(tids[0], 991)
            self.assertEqual(tids[-1], 999)
            self.assertEqual(res["finish_reason"], "stop")
            base = (10 + idx) % 50
            for j in range(1, target_lens[idx] - 2):
                self.assertEqual(tids[j], 500 + base * 10 + j, f"req {idx} tok {j} bleed!")

        # 2. Verify PREFILL_MULTI batched arrivals AND active_slots reached 8 AND refilled immediately!
        stats = self.handler_cls.cb_scheduler.snapshot_stats()
        self.assertGreaterEqual(stats["total_prefill_multi_calls"], 1)
        self.assertEqual(stats["max_concurrent_active_slots"], 8)
        # With 12 requests of lengths 3..12, verify slot reuse happened while long requests were still active!
        full_batches = [b for b in self.worker.step_batch_calls if len(b) == 8]
        self.assertGreaterEqual(len(full_batches), 3, f"expected >=3 full 8-slot batches, got {self.worker.step_batch_calls}")

        # 3. Health endpoint reports scheduler telemetry
        st, health = _http_get_json(f"{self.base_url}/health")
        self.assertEqual(st, 200)
        self.assertTrue(health["continuous_batching"])
        self.assertEqual(health["scheduler"]["total_requests"], 12)

    def test_b_multiturn_prefix_affinity_hits_warm_cached_slots(self) -> None:
        """Multi-turn Turn-2 requests hit exact warm cached slots (cached_tok > 0, append=True)."""
        turn1_prompts = [
            [1005, 11, 21, 31, 41],
            [1005, 12, 22, 32, 42],
            [1005, 13, 23, 33, 43],
            [1005, 14, 24, 34, 44],
        ]
        # Turn 1: run 4 sessions concurrently onto 4 slots
        def call_chat(prompt: List[int]) -> Dict[str, Any]:
            status, body = _http_post_json(
                f"{self.base_url}/v1/chat/completions",
                {"prompt_token_ids": prompt, "max_tokens": 32, "return_token_ids": True},
            )
            self.assertEqual(status, 200)
            return body

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            t1_res = list(ex.map(call_chat, turn1_prompts))

        for r in t1_res:
            self.assertEqual(r["inkd_timing"]["cached_prompt_tokens"], 0)

        # Build Turn 2 prompts in REVERSED order: exact [prompt1 + emitted1[:-1] + user_delta]!
        # (Remember EOS token emitted1[-1] was NOT stepped into KV, so exact KV contents == prompt1 + emitted1[:-1])
        turn2_prompts = []
        expected_cached = []
        for p1, r1 in reversed(list(zip(turn1_prompts, t1_res))):
            emitted_no_eos = r1["completion_token_ids"][:-1]
            p2 = p1 + emitted_no_eos + [777, 778, 779]
            turn2_prompts.append(p2)
            expected_cached.append(len(p1) + len(emitted_no_eos))

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            t2_res = list(ex.map(call_chat, turn2_prompts))

        for i, r2 in enumerate(t2_res):
            cached_tok = r2["inkd_timing"]["cached_prompt_tokens"]
            self.assertEqual(cached_tok, expected_cached[i], f"Turn 2 req {i} missed warm prefix cache!")
            self.assertGreater(cached_tok, 0)

        # Verify worker received append=True with exact delta length == 3 on Turn 2!
        append_deltas = [
            it["len"]
            for call in self.worker.prefill_multi_calls
            for it in call
            if it["append"]
        ] + [c["len"] for c in self.worker.prefill_slot_calls if c["append"]]
        self.assertEqual(len(append_deltas), 4)
        self.assertTrue(all(d == 3 for d in append_deltas), f"expected delta=3, got {append_deltas}")

        # Brand-new 5th session should take an EMPTY slot (0 cached) without evicting sessions 0..3!
        new_res = call_chat([1004, 19, 29, 39])
        self.assertEqual(new_res["inkd_timing"]["cached_prompt_tokens"], 0)
        # Follow-up Turn 3 on session 0 should STILL hit its warm slot!
        s0_t2_p = turn2_prompts[-1]
        s0_t2_r = t2_res[-1]
        s0_t3_p = s0_t2_p + s0_t2_r["completion_token_ids"][:-1] + [888, 889]
        s0_t3_r = call_chat(s0_t3_p)
        self.assertEqual(
            s0_t3_r["inkd_timing"]["cached_prompt_tokens"],
            len(s0_t2_p) + len(s0_t2_r["completion_token_ids"]) - 1,
        )

    def test_c_rl_rollout_batch_and_reload_adapter_intact(self) -> None:
        """/v1/rl_rollout_batch, /v1/batch_completions (Mode A & B), and /v1/reload_adapter stay 100% intact."""
        # 1. Warm up a slot via /v1/chat/completions
        p1 = [1005, 31, 32, 33]
        st, r1 = _http_post_json(
            f"{self.base_url}/v1/chat/completions",
            {"prompt_token_ids": p1, "max_tokens": 16, "return_token_ids": True},
        )
        self.assertEqual(st, 200)

        # 2. POST /v1/rl_rollout_batch (Mode A: shared-prefix G=4)
        st, rb_a = _http_post_json(
            f"{self.base_url}/v1/rl_rollout_batch",
            {"prompt_token_ids": [100, 101, 102], "G": 4, "max_tokens": 8, "temperature": 0.7},
        )
        self.assertEqual(st, 200)
        self.assertEqual(rb_a["object"], "batch.completion")
        self.assertEqual(len(rb_a["choices"]), 4)
        self.assertEqual(len(rb_a["choices"][0]["logprobs"]), len(rb_a["choices"][0]["token_ids"]))

        # 3. POST /v1/batch_completions (Mode B: grouped heterogeneous using PREFILL_MULTI!)
        pm_before = len(self.worker.prefill_multi_calls)
        st, rb_b = _http_post_json(
            f"{self.base_url}/v1/batch_completions",
            {
                "requests": [
                    {"prompt_token_ids": [1004, 1, 2], "max_tokens": 8},
                    {"prompt_token_ids": [1005, 3, 4, 5], "max_tokens": 8},
                    {"prompt_token_ids": [1006, 6, 7, 8, 9], "max_tokens": 8},
                ]
            },
        )
        self.assertEqual(st, 200)
        self.assertEqual(len(rb_b["choices"]), 3)
        self.assertGreater(len(self.worker.prefill_multi_calls), pm_before, "Mode B should use PREFILL_MULTI!")

        # 4. POST /v1/reload_adapter loads adapter and clears prefix cache cleanly
        st, rel = _http_post_json(
            f"{self.base_url}/v1/reload_adapter",
            {"adapter_path": "/tmp/fake_adapter.safetensors"},
        )
        self.assertEqual(st, 200)
        self.assertEqual(rel["status"], "ok")
        self.assertEqual(rel["rank"], 32)
        self.assertTrue(rel["kv_cache_cleared"])

        # Follow-up after reload_adapter MUST NOT hit stale cache (cached_prompt_tokens == 0)!
        p2 = p1 + r1["completion_token_ids"][:-1] + [901, 902]
        st, r2 = _http_post_json(
            f"{self.base_url}/v1/chat/completions",
            {"prompt_token_ids": p2, "max_tokens": 16, "return_token_ids": True},
        )
        self.assertEqual(st, 200)
        self.assertEqual(r2["inkd_timing"]["cached_prompt_tokens"], 0)

        # Reset to stock
        st, rel2 = _http_post_json(f"{self.base_url}/v1/reload_adapter", {"adapter_path": ""})
        self.assertEqual(st, 200)
        self.assertEqual(rel2["rank"], 0)

    def test_d_disabled_cb_fallback_and_worker_wire_parsing(self) -> None:
        """continuous_batching=False uses legacy generate_stream, and WorkerClient parses PREFILL_MULTI & cached_tok."""
        # 1. Verify continuous_batching=False routes through worker.generate_stream
        w2 = StatefulMockWorker(num_slots=4, max_context=4096, step_delay_s=0.0)
        h2 = srv.make_handler(self.codec, w2, "inkling-test", default_effort=0.5, continuous_batching=False)
        self.assertIsNone(h2.cb_scheduler)
        srv2 = ThreadingHTTPServer(("127.0.0.1", 0), h2)
        t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
        t2.start()
        try:
            url2 = f"http://127.0.0.1:{srv2.server_address[1]}"
            st, body = _http_post_json(
                f"{url2}/v1/chat/completions",
                {"prompt_token_ids": [100, 101, 102], "max_tokens": 8},
            )
            self.assertEqual(st, 200)
            self.assertEqual(w2.generate_stream_calls, 1)
        finally:
            srv2.shutdown()
            srv2.server_close()
            t2.join(timeout=5)

        # 2. Verify real WorkerClient pipe protocol for PREFILL_MULTI and PREFILL_BATCH cached_tok/delta_tok
        mock_script = (
            "import sys\n"
            "print('READY 16384 4', flush=True)\n"
            "for ln in sys.stdin:\n"
            "    ln = ln.strip()\n"
            "    if ln == 'QUIT':\n"
            "        print('BYE', flush=True)\n"
            "        break\n"
            "    elif ln.startswith('PREFILL_MULTI '):\n"
            "        items = ln[14:].split()\n"
            "        out = ['OK_PREFILL_MULTI', '12.34']\n"
            "        for it in items:\n"
            "            sl, ap, tp, pp, sd, csv = it.split(':')\n"
            "            toks = csv.split(',')\n"
            "            out.append(f'{sl}:{len(toks) + (100 if ap == \"1\" else 0)}:{int(toks[-1]) + 1}:-0.250000')\n"
            "        print(' '.join(out), flush=True)\n"
            "    elif ln.startswith('GEN_BATCH '):\n"
            "        print('PREFILL_BATCH 128 4.50 0.350 cached_tok=100 delta_tok=28', flush=True)\n"
            "        print('SLOT_BATCH 0 stop 2 10,20 -0.100000,-0.200000', flush=True)\n"
            "        print('DONE_BATCH 1 2 5.00 400.00 2.50 98.00 0.10 1.00', flush=True)\n"
        )
        wc = srv.WorkerClient([sys.executable, "-c", mock_script])
        try:
            self.assertEqual(wc.num_slots, 4)
            pf_ms, res = wc.prefill_multi([
                {"slot": 0, "append": True, "temperature": 0.0, "top_p": 1.0, "seed": 1, "token_ids": [11, 12]},
                {"slot": 2, "append": False, "temperature": 0.7, "top_p": 0.95, "seed": 2, "token_ids": [21, 22, 23]},
            ])
            self.assertAlmostEqual(pf_ms, 12.34, places=2)
            self.assertEqual(len(res), 2)
            self.assertEqual(res[0]["slot"], 0)
            self.assertEqual(res[0]["pos"], 102)
            self.assertEqual(res[0]["first_token_id"], 13)
            self.assertEqual(res[1]["slot"], 2)
            self.assertEqual(res[1]["pos"], 3)
            self.assertEqual(res[1]["first_token_id"], 24)

            gb = wc.generate_batch([1] * 128, 1, 8, 20, 0.0, 1.0, [42])
            self.assertEqual(gb["prompt_tokens"], 128)
            self.assertEqual(gb["cached_prompt_tokens"], 100)
            self.assertEqual(gb["delta_prompt_tokens"], 28)
        finally:
            wc.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
