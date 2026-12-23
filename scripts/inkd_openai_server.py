#!/usr/bin/env python3
"""OpenAI-compatible HTTP/SSE server wrapping persistent `inkd_worker` for Inkling-2-Small EXL3.

Supports:
  - Exact upstream `chat_template.jinja` rendering (system/user/assistant/tool, `tools`, `reasoning_effort`)
  - Exact upstream `response_template` parsing (`reasoning_content`, `content`, multi-tool `tool_calls`)
  - Exact multi-turn KV prefix cache reuse inside persistent `inkd_worker`
  - True incremental SSE streaming (`text/event-stream`) AND non-streaming JSON fallback
  - `GET /health` and `GET /v1/models`
"""
from __future__ import annotations

import argparse
import array
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import heapq
import json
import os
import queue
import re
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Iterator, List, Optional, Tuple

import jinja2
from tokenizers import Tokenizer

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from inkd_vision import (
    DEFAULT_CONTENT_IMAGE_TOKEN_ID,
    DEFAULT_END_MESSAGE_TOKEN_ID,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IMAGE_TOKEN_ID,
    ImageSpan,
    InklingVisionEncoder,
    write_image_embeds_file,
)


EFFORT_MAP = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.3,
    "medium": 0.5,
    "high": 0.7,
    "xhigh": 0.9,
    "max": 0.99,
}


def resolve_effort(
    req_effort: Any,
    default_effort: float,
    chat_template_kwargs: Optional[Dict[str, Any]] = None,
) -> float:
    if req_effort is None:
        if isinstance(chat_template_kwargs, dict) and chat_template_kwargs.get("enable_thinking") is False:
            return 0.0
        return default_effort
    if isinstance(req_effort, str):
        k = req_effort.strip().lower()
        if k in EFFORT_MAP:
            return EFFORT_MAP[k]
        try:
            v = float(k)
        except ValueError:
            return default_effort
    else:
        try:
            v = float(req_effort)
        except (TypeError, ValueError):
            return default_effort
    # Allow both [0.0..0.99] (Inkling native) and [1..100] (neon-bench-v2 integer effort)
    if v > 1.0:
        v = v / 100.0
    return max(0.0, min(0.99, v))


class InklingChatCodec:
    def __init__(
        self,
        model_dir: str,
        strip_old_thinking: bool = False,
        trim_loop_thinking: bool = False,
        strip_thinking_bucket_chars: int = 0,
    ):
        self.model_dir = model_dir
        self.strip_old_thinking = bool(strip_old_thinking)
        self.trim_loop_thinking = bool(trim_loop_thinking)
        self.strip_thinking_bucket_chars = max(0, int(strip_thinking_bucket_chars))
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.eos_id = self.tok.token_to_id("<|content_model_end_sampling|>")
        if self.eos_id is None:
            self.eos_id = 200006
        proc_cfg_path = os.path.join(model_dir, "processor_config.json")
        img_tok_str = DEFAULT_IMAGE_TOKEN
        if os.path.isfile(proc_cfg_path):
            try:
                with open(proc_cfg_path, "r", encoding="utf-8") as pf:
                    img_tok_str = str(json.load(pf).get("image_token", DEFAULT_IMAGE_TOKEN))
            except Exception:
                img_tok_str = DEFAULT_IMAGE_TOKEN
        self.image_token = img_tok_str
        img_tid = self.tok.token_to_id(img_tok_str)
        self.image_token_id = img_tid if img_tid is not None else DEFAULT_IMAGE_TOKEN_ID
        cimg_tid = self.tok.token_to_id("<|content_image|>")
        self.content_image_token_id = cimg_tid if cimg_tid is not None else DEFAULT_CONTENT_IMAGE_TOKEN_ID
        endm_tid = self.tok.token_to_id("<|end_message|>")
        self.end_message_token_id = endm_tid if endm_tid is not None else DEFAULT_END_MESSAGE_TOKEN_ID
        self.special_by_id: Dict[int, str] = {}
        for name in (
            "<|message_model|>",
            "<|content_thinking|>",
            "<|content_text|>",
            "<|content_tool_error|>",
            "<|content_invoke_tool_text|>",
            "<|content_invoke_tool_json|>",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
        ):
            tid = self.tok.token_to_id(name)
            if tid is not None:
                self.special_by_id[tid] = name

        jinja_path = os.path.join(model_dir, "chat_template.jinja")
        with open(jinja_path, "r", encoding="utf-8") as f:
            src = f.read()
        # Strip HF-specific {% generation %} / {% endgeneration %} training tags
        src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", src)
        env = jinja2.Environment(autoescape=False, keep_trailing_newline=True)

        def _raise_exc(msg: str) -> str:
            raise ValueError(msg)

        def _tojson(val: Any, sort_keys: bool = False, separators: Any = None, ensure_ascii: bool = False) -> str:
            return json.dumps(val, sort_keys=sort_keys, separators=separators, ensure_ascii=ensure_ascii)

        env.globals["raise_exception"] = _raise_exc
        env.filters["tojson"] = _tojson
        self.tmpl = env.from_string(src)
        # Bit-exact per-chunk token cache (special tokens <|end_message|> / <|content_model_end_sampling|>
        # are atomic BPE boundaries verified against upstream tokenizer.json + chat_template.jinja).
        self._tok_cache_lock = threading.Lock()
        self._tok_cache: "OrderedDict[Tuple[int, bytes], List[int]]" = OrderedDict()
        self._tok_cache_max = 16384

    _ROLE_TOKEN = {
        "user": "<|message_user|>",
        "assistant": "<|message_model|>",
        "system": "<|message_system|>",
        "tool": "<|message_tool|>",
    }
    _TEMPLATE_EFFORT_MAP = {
        "none": 0.0,
        "minimal": 0.1,
        "low": 0.2,
        "medium": 0.7,
        "high": 0.9,
        "xhigh": 0.99,
        "max": 0.99,
    }

    def _encode_chunk_cached(self, text: str) -> List[int]:
        if not text:
            return []
        raw = text.encode("utf-8")
        key = (len(raw), hashlib.blake2b(raw, digest_size=16).digest())
        with self._tok_cache_lock:
            hit = self._tok_cache.get(key)
            if hit is not None:
                self._tok_cache.move_to_end(key)
                return hit
        ids = list(self.tok.encode(text, add_special_tokens=False).ids)
        with self._tok_cache_lock:
            self._tok_cache[key] = ids
            self._tok_cache.move_to_end(key)
            if len(self._tok_cache) > self._tok_cache_max:
                self._tok_cache.popitem(last=False)
        return ids

    @classmethod
    def _render_effort_block(cls, reasoning_effort: Any) -> str:
        eff = 0.9 if reasoning_effort is None else reasoning_effort
        if isinstance(eff, str):
            key = eff.strip()
            if key not in cls._TEMPLATE_EFFORT_MAP:
                raise ValueError(f"Unknown reasoning_effort: {eff}")
            num = float(cls._TEMPLATE_EFFORT_MAP[key])
        else:
            num = float(eff)
        if num < 0.0 or num > 0.99:
            raise ValueError("reasoning_effort must be in [0.0, 0.99]")
        num_s = "0" if num == 0.0 else str(num)
        return f"<|message_system|><|content_text|>Thinking effort level: {num_s}<|end_message|>"

    @staticmethod
    def _render_tools_block(tools: List[Dict[str, Any]]) -> str:
        specs = []
        for tool in tools:
            fn = tool["function"] if ("function" in tool and tool["function"] is not None) else tool
            specs.append({
                "description": fn.get("description") or "",
                "name": fn["name"],
                "parameters": fn.get("parameters") or {},
                "type": tool.get("type") or "function",
            })
        payload = json.dumps(specs, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return f"<|message_system|>tool_declare<|content_xml|>{payload}<|end_message|>"

    @classmethod
    def _render_single_text_message(
        cls,
        cm: Dict[str, Any],
        tc_id_to_names: Dict[Any, List[str]],
    ) -> str:
        role = cm.get("role")
        if role not in cls._ROLE_TOKEN:
            raise ValueError(f"Unknown message role: {role}")
        header = cls._ROLE_TOKEN[role]
        name = cm.get("name")
        if role == "tool":
            if name:
                header = header + str(name)
            else:
                tcid = cm.get("tool_call_id")
                if tcid:
                    matched = tc_id_to_names.get(tcid)
                    if matched:
                        header = header + "".join(matched)
        elif role == "assistant" and name:
            header = header + str(name)

        parts: List[str] = []
        rc = cm.get("reasoning_content")
        tcs = cm.get("tool_calls")
        if role == "assistant" and rc:
            parts.append(f"{header}<|content_thinking|>{rc}<|end_message|>")

        content = cm.get("content")
        if isinstance(content, str) and (content or not (role == "assistant" and (tcs or rc))):
            parts.append(f"{header}<|content_text|>{content}<|end_message|>")
        elif content:
            raise ValueError("Non-string content in text-only fast path")

        if role == "assistant" and tcs:
            for tc in tcs:
                fn = tc.get("function") or {}
                fn_name = fn.get("name")
                if not isinstance(fn_name, str):
                    raise ValueError("tool call function name must be a string")
                if name and name != fn_name:
                    raise ValueError(f"assistant name {name} does not match its tool call {fn_name}")
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    raise ValueError("tool call arguments must be a parsed object, not a JSON string; canonicalize upstream")
                if not isinstance(args, dict):
                    raise ValueError("tool call arguments must be an object")
                name_j = json.dumps(fn_name, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                if args:
                    kv_parts = [
                        f'{json.dumps(k, ensure_ascii=False)}:{json.dumps(v, separators=(",", ":"), ensure_ascii=False)}'
                        for k, v in sorted(args.items(), key=lambda kv: kv[0])
                    ]
                    args_j = "{" + ",".join(kv_parts) + "}"
                else:
                    args_j = "{}"
                parts.append(
                    f'<|message_model|>{fn_name}<|content_invoke_tool_json|>{{"name":{name_j},"args":{args_j}}}<|end_message|>'
                )

        if role == "assistant":
            parts.append("<|content_model_end_sampling|>")
        return "".join(parts)

    def render_prompt_ids_legacy(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        reasoning_effort: float = 0.9,
    ) -> List[int]:
        cmsgs = self.canonicalize_messages(messages)
        rendered = self.tmpl.render(
            messages=cmsgs,
            tools=tools or None,
            reasoning_effort=reasoning_effort,
        )
        return list(self.tok.encode(rendered, add_special_tokens=False).ids)

    @staticmethod
    def _is_image_part(part: Any) -> bool:
        return isinstance(part, dict) and part.get("type") in ("image", "input_image", "image_url")

    @classmethod
    def has_image_parts(cls, messages: List[Dict[str, Any]]) -> bool:
        for m in messages:
            content = m.get("content") if isinstance(m, dict) else None
            if isinstance(content, list):
                for part in content:
                    if cls._is_image_part(part):
                        return True
        return False

    def canonicalize_messages(
        self,
        messages: List[Dict[str, Any]],
        *,
        strip_old_thinking: Optional[bool] = None,
        trim_loop_thinking: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        cmsgs, _ = self.canonicalize_multimodal_messages(
            messages,
            keep_images=False,
            strip_old_thinking=strip_old_thinking,
            trim_loop_thinking=trim_loop_thinking,
        )
        return cmsgs

    @staticmethod
    def trim_repeated_tail_cycles(text: str, min_period: int = 12, max_period: int = 2400) -> str:
        """Collapse exact verbatim repetition loops at the tail of a thinking block (keeps 1 copy)."""
        s = text.rstrip()
        n = len(s)
        if n < 72:
            return text
        anchor_len = 24
        for off in (0, 40, 120, 260):
            end = n - off
            if end < anchor_len * 2:
                continue
            anchor = s[end - anchor_len : end]
            search_hi = end - anchor_len
            while search_hi >= anchor_len:
                prev = s.rfind(anchor, 0, search_hi)
                if prev < 0:
                    break
                p = (end - anchor_len) - prev
                if p > max_period:
                    break
                if p >= min_period and end >= 2 * p:
                    pat = s[end - p : end]
                    if s[end - 2 * p : end - p] == pat:
                        reps = 2
                        pos = end - 2 * p
                        while pos >= p and s[pos - p : pos] == pat:
                            reps += 1
                            pos -= p
                        # Trigger on >=3 exact cycles (or >=2 long cycles >=120 chars)
                        if reps >= 3 or (reps >= 2 and p >= 120):
                            while pos > 0 and s[pos - 1] == s[pos + p - 1]:
                                pos -= 1
                            return s[: pos + p]
                search_hi = prev
        return text

    def canonicalize_multimodal_messages(
        self,
        messages: List[Dict[str, Any]],
        keep_images: bool = True,
        *,
        strip_old_thinking: Optional[bool] = None,
        trim_loop_thinking: Optional[bool] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        out: List[Dict[str, Any]] = []
        image_parts: List[Dict[str, Any]] = []
        last_user_idx = -1
        strip_cum_chars: Optional[List[int]] = None
        strip_cutoff_chars = 0
        eff_strip_old = self.strip_old_thinking if strip_old_thinking is None else bool(strip_old_thinking)
        eff_trim_loop = self.trim_loop_thinking if trim_loop_thinking is None else bool(trim_loop_thinking)
        if eff_strip_old:
            for idx, m in enumerate(messages):
                if isinstance(m, dict) and m.get("role") == "user":
                    last_user_idx = idx
            if self.strip_thinking_bucket_chars > 0:
                # Prefix-monotone bucketed strip: accumulate NON-thinking chars so stripping earlier
                # reasoning_content NEVER shifts cum_chars or mutates the KV prefix between bucket boundaries!
                strip_cum_chars = []
                acc_chars = 0
                for m in messages:
                    n_ch = 0
                    if isinstance(m, dict):
                        cval = m.get("content")
                        if isinstance(cval, str):
                            n_ch += len(cval)
                        elif isinstance(cval, list):
                            for part in cval:
                                if isinstance(part, str):
                                    n_ch += len(part)
                                elif isinstance(part, dict) and isinstance(part.get("text"), str):
                                    n_ch += len(part["text"])
                        tcs = m.get("tool_calls")
                        if tcs:
                            try:
                                n_ch += len(json.dumps(tcs, ensure_ascii=False, separators=(",", ":")))
                            except Exception:
                                n_ch += len(str(tcs))
                    acc_chars += n_ch
                    strip_cum_chars.append(acc_chars)
                b_sz = self.strip_thinking_bucket_chars
                strip_cutoff_chars = (acc_chars // b_sz) * b_sz
        for idx, m in enumerate(messages):
            cm: Dict[str, Any] = dict(m)
            role = cm.get("role", "user")
            if role == "assistant":
                do_strip = False
                if eff_strip_old and idx < last_user_idx:
                    if strip_cum_chars is not None:
                        do_strip = (strip_cum_chars[idx] <= strip_cutoff_chars)
                    else:
                        do_strip = True
                if do_strip:
                    cm.pop("reasoning_content", None)
                elif eff_trim_loop and isinstance(cm.get("reasoning_content"), str) and cm["reasoning_content"]:
                    cm["reasoning_content"] = self.trim_repeated_tail_cycles(cm["reasoning_content"])
            if cm.get("content") is None:
                cm["content"] = ""
            elif isinstance(cm.get("content"), list):
                raw_parts = cm["content"]
                msg_has_imgs = keep_images and any(self._is_image_part(p) for p in raw_parts)
                if not msg_has_imgs:
                    parts_txt: List[str] = []
                    for part in raw_parts:
                        if isinstance(part, str):
                            parts_txt.append(part)
                        elif isinstance(part, dict) and isinstance(part.get("text"), str):
                            parts_txt.append(part["text"])
                    cm["content"] = "\n".join(parts_txt)
                else:
                    norm_parts: List[Dict[str, Any]] = []
                    for part in raw_parts:
                        if isinstance(part, str):
                            norm_parts.append({"type": "text", "text": part})
                        elif self._is_image_part(part):
                            image_parts.append(part)
                            norm_parts.append({"type": part.get("type", "image_url")})
                        elif isinstance(part, dict):
                            ptype = part.get("type")
                            if ptype is None or ptype in ("text", "input_text"):
                                norm_parts.append({"type": "text", "text": part.get("text", "") if isinstance(part.get("text"), str) else ""})
                            else:
                                norm_parts.append(part)
                    cm["content"] = norm_parts
            if role == "assistant" and cm.get("tool_calls"):
                new_tcs = []
                for tc in cm["tool_calls"]:
                    tc_c = dict(tc)
                    fn = dict(tc_c.get("function") or {})
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        s = raw_args.strip()
                        if not s:
                            fn["arguments"] = {}
                        else:
                            try:
                                parsed = json.loads(s)
                                fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                            except Exception:
                                fn["arguments"] = {}
                    elif not isinstance(raw_args, dict):
                        fn["arguments"] = {}
                    tc_c["function"] = fn
                    new_tcs.append(tc_c)
                cm["tool_calls"] = new_tcs
            out.append(cm)
        return out, image_parts

    def render_prompt_ids(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        reasoning_effort: float = 0.9,
        *,
        strip_old_thinking: Optional[bool] = None,
        trim_loop_thinking: Optional[bool] = None,
    ) -> List[int]:
        cmsgs = self.canonicalize_messages(
            messages,
            strip_old_thinking=strip_old_thinking,
            trim_loop_thinking=trim_loop_thinking,
        )
        # Pre-index assistant tool_call_id -> [fn.name, ...] in O(M) to replace Jinja's O(M^2) loop!
        tc_id_to_names: Dict[Any, List[str]] = {}
        for cm in cmsgs:
            if cm.get("role") == "assistant" and cm.get("tool_calls"):
                for tc in cm["tool_calls"]:
                    tid = tc.get("id")
                    fn = tc.get("function")
                    if tid is not None and isinstance(fn, dict) and "name" in fn and fn["name"] is not None:
                        tc_id_to_names.setdefault(tid, []).append(str(fn["name"]))

        out_ids: List[int] = []
        if tools:
            tools_str = self._render_tools_block(tools)
            out_ids.extend(self._encode_chunk_cached(tools_str))

        effort_emitted = False
        effort_ids: Optional[List[int]] = None

        for cm in cmsgs:
            role = cm.get("role")
            if role not in self._ROLE_TOKEN:
                raise ValueError(f"Unknown message role: {role}")
            if not effort_emitted and role != "system":
                if effort_ids is None:
                    effort_ids = self._encode_chunk_cached(self._render_effort_block(reasoning_effort))
                out_ids.extend(effort_ids)
                effort_emitted = True
            msg_str = self._render_single_text_message(cm, tc_id_to_names)
            out_ids.extend(self._encode_chunk_cached(msg_str))

        if not effort_emitted:
            if effort_ids is None:
                effort_ids = self._encode_chunk_cached(self._render_effort_block(reasoning_effort))
            out_ids.extend(effort_ids)
        return out_ids

    def render_multimodal_prompt(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        reasoning_effort: float = 0.9,
        vision_encoder: Optional[InklingVisionEncoder] = None,
        *,
        strip_old_thinking: Optional[bool] = None,
        trim_loop_thinking: Optional[bool] = None,
    ) -> Tuple[List[int], List[ImageSpan]]:
        """Renders prompt token IDs and expands each image placeholder into `num_tokens` copies of
        `<|unused_200054|>` (`200054`) with exact `start_pos` aligned `ImageSpan` entries.

        For pure text-only messages, returns `(render_prompt_ids(...), [])` with 0 overhead.
        """
        if not self.has_image_parts(messages):
            return (
                self.render_prompt_ids(
                    messages,
                    tools=tools,
                    reasoning_effort=reasoning_effort,
                    strip_old_thinking=strip_old_thinking,
                    trim_loop_thinking=trim_loop_thinking,
                ),
                [],
            )
        if vision_encoder is None:
            raise ValueError("Image content received, but vision encoder is disabled (--vision off)")

        cmsgs, image_parts = self.canonicalize_multimodal_messages(
            messages,
            keep_images=True,
            strip_old_thinking=strip_old_thinking,
            trim_loop_thinking=trim_loop_thinking,
        )
        # Render template first so template-level validation (e.g. role check) fails fast before encoding images.
        rendered = self.tmpl.render(
            messages=cmsgs,
            tools=tools or None,
            reasoning_effort=reasoning_effort,
        )
        encoded_items = [vision_encoder.encode_part(part) for part in image_parts]
        base_ids = list(self.tok.encode(rendered, add_special_tokens=False).ids)

        cimg_id = self.content_image_token_id
        img_id = self.image_token_id
        endm_id = self.end_message_token_id

        expanded_ids: List[int] = []
        spans: List[ImageSpan] = []
        img_idx = 0
        i = 0
        n = len(base_ids)
        while i < n:
            if (
                i + 2 < n
                and base_ids[i] == cimg_id
                and base_ids[i + 1] == img_id
                and base_ids[i + 2] == endm_id
                and img_idx < len(encoded_items)
            ):
                enc, hit, enc_ms = encoded_items[img_idx]
                expanded_ids.append(cimg_id)
                start_pos = len(expanded_ids)
                expanded_ids.extend([img_id] * enc.num_tokens)
                expanded_ids.append(endm_id)
                spans.append(
                    ImageSpan(
                        start_pos=start_pos,
                        num_tokens=enc.num_tokens,
                        hash64=enc.hash64,
                        bf16_bytes=enc.bf16_bytes,
                        grid_h=enc.grid_h,
                        grid_w=enc.grid_w,
                        width=enc.width,
                        height=enc.height,
                        cache_hit=hit,
                        encode_ms=enc_ms,
                    )
                )
                img_idx += 1
                i += 3
            else:
                expanded_ids.append(base_ids[i])
                i += 1

        if img_idx != len(encoded_items):
            raise ValueError(
                f"Multimodal image placeholder count mismatch: expanded {img_idx} of {len(encoded_items)} images"
            )
        return expanded_ids, spans


class IncrementalResponseParser:
    """Streams Inkling-2-Small native output blocks into OpenAI (reasoning_content, content, tool_calls).

    Streams `reasoning_content`, `content`, AND `tool_calls` (header + incremental `function.arguments` deltas)
    token-by-token per the OpenAI SSE specification.
    """

    def __init__(self, codec: InklingChatCodec, req_id: str):
        self.codec = codec
        self.req_id = req_id
        self.state = "idle"  # idle | thinking | text | tool_json
        self.header_ids: List[int] = []
        self.block_ids: List[int] = []
        self.emitted_text_len = 0
        self.tool_calls: List[Dict[str, Any]] = []
        self.reasoning_parts: List[str] = []
        self.content_parts: List[str] = []
        # Incremental tool_json streaming state
        self._tc_idx = -1
        self._tc_id = ""
        self._tc_name = ""
        self._tc_header_emitted = False
        self._tc_args_start = -1
        self._tc_scan_pos = 0
        self._tc_emitted_pos = 0
        self._tc_depth = 0
        self._tc_in_str = False
        self._tc_esc = False
        self._tc_args_closed = False
        self._tc_streamed_parts: List[str] = []

    def _reset_tc_state(self) -> None:
        self._tc_idx = -1
        self._tc_id = ""
        self._tc_name = ""
        self._tc_header_emitted = False
        self._tc_args_start = -1
        self._tc_scan_pos = 0
        self._tc_emitted_pos = 0
        self._tc_depth = 0
        self._tc_in_str = False
        self._tc_esc = False
        self._tc_args_closed = False
        self._tc_streamed_parts = []

    @staticmethod
    def _append_tc_delta(tcs_out: List[Dict[str, Any]], delta_tc: Dict[str, Any]) -> None:
        """Append a tool_call SSE delta, coalescing consecutive deltas for the same index in one chunk."""
        if tcs_out and tcs_out[-1].get("index") == delta_tc.get("index") and "id" not in delta_tc:
            prev_fn = tcs_out[-1].get("function")
            cur_fn = delta_tc.get("function")
            if isinstance(prev_fn, dict) and isinstance(cur_fn, dict) and "arguments" in cur_fn:
                prev_fn["arguments"] = prev_fn.get("arguments", "") + cur_fn["arguments"]
                return
        tcs_out.append(delta_tc)

    @staticmethod
    def _scan_outer_wrapper(s: str) -> Tuple[Optional[str], int]:
        """Parse top-level keys of `{"name": "...", "args": {...}}` incrementally.

        Returns `(found_name_or_None, args_open_brace_index_or_-1)`.
        Only matches `"args"` / `"arguments"` at top-level depth 1 when its value opens `{`.
        """
        n = len(s)
        i = 0
        while i < n and s[i] in " \t\r\n":
            i += 1
        if i >= n or s[i] != "{":
            return None, -1
        i += 1
        found_name: Optional[str] = None
        while i < n:
            while i < n and s[i] in " \t\r\n,":
                i += 1
            if i >= n or s[i] != '"':
                return found_name, -1
            # Parse top-level key string
            k_start = i
            i += 1
            esc = False
            while i < n:
                ch = s[i]
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    break
                i += 1
            if i >= n:
                return found_name, -1
            try:
                key = json.loads(s[k_start : i + 1])
            except Exception:
                return found_name, -1
            i += 1
            while i < n and s[i] in " \t\r\n":
                i += 1
            if i >= n or s[i] != ":":
                return found_name, -1
            i += 1
            while i < n and s[i] in " \t\r\n":
                i += 1
            if i >= n:
                return found_name, -1

            if key in ("args", "arguments"):
                if s[i] == "{":
                    return found_name, i
                return found_name, -1

            # Skip non-args value cleanly (string, nested object/array, or primitive)
            v_start = i
            ch0 = s[i]
            if ch0 == '"':
                i += 1
                esc = False
                while i < n:
                    ch = s[i]
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        break
                    i += 1
                if i >= n:
                    return found_name, -1
                if key == "name":
                    try:
                        val = json.loads(s[v_start : i + 1])
                        if isinstance(val, str) and val:
                            found_name = val
                    except Exception:
                        pass
                i += 1
            elif ch0 in "{[":
                depth = 0
                in_str = False
                esc = False
                while i < n:
                    ch = s[i]
                    if in_str:
                        if esc:
                            esc = False
                        elif ch == "\\":
                            esc = True
                        elif ch == '"':
                            in_str = False
                    else:
                        if ch == '"':
                            in_str = True
                        elif ch in "{[":
                            depth += 1
                        elif ch in "}]":
                            depth -= 1
                            if depth == 0:
                                i += 1
                                break
                    i += 1
                else:
                    return found_name, -1
            else:
                while i < n and s[i] not in ",} \t\r\n":
                    i += 1
        return found_name, -1

    def _begin_tool_json(self, tcs_out: List[Dict[str, Any]]) -> None:
        self._reset_tc_state()
        self.state = "tool_json"
        self.block_ids = []
        self.emitted_text_len = 0
        hdr_name = self.codec.tok.decode(self.header_ids, skip_special_tokens=True).strip()
        if hdr_name:
            self._tc_idx = len(self.tool_calls)
            self._tc_id = f"call_{self.req_id}_{self._tc_idx}"
            self._tc_name = hdr_name
            self._tc_header_emitted = True
            self._append_tc_delta(
                tcs_out,
                {
                    "index": self._tc_idx,
                    "id": self._tc_id,
                    "type": "function",
                    "function": {"name": self._tc_name, "arguments": ""},
                },
            )

    def _stream_tool_json_deltas(self, tcs_out: List[Dict[str, Any]], final: bool = False) -> None:
        if self.state != "tool_json" or not self.block_ids or self._tc_args_closed:
            return
        full = self.codec.tok.decode(self.block_ids, skip_special_tokens=False)
        safe_end = len(full)
        if not final and full.endswith("\ufffd"):
            safe_end -= 1
        if safe_end <= 0:
            return

        if self._tc_args_start < 0 or not self._tc_header_emitted:
            found_name, args_pos = self._scan_outer_wrapper(full[:safe_end])
            if not self._tc_header_emitted and found_name:
                self._tc_idx = len(self.tool_calls)
                self._tc_id = f"call_{self.req_id}_{self._tc_idx}"
                self._tc_name = found_name
                self._tc_header_emitted = True
                self._append_tc_delta(
                    tcs_out,
                    {
                        "index": self._tc_idx,
                        "id": self._tc_id,
                        "type": "function",
                        "function": {"name": self._tc_name, "arguments": ""},
                    },
                )
            if self._tc_args_start < 0 and args_pos >= 0:
                self._tc_args_start = args_pos
                self._tc_scan_pos = args_pos
                self._tc_emitted_pos = args_pos
                self._tc_depth = 0
                self._tc_in_str = False
                self._tc_esc = False

        if self._tc_args_start < 0 or not self._tc_header_emitted:
            return

        # Advance string/escape-aware brace depth from _tc_scan_pos up to safe_end
        p = self._tc_scan_pos
        emit_end = safe_end
        while p < safe_end:
            ch = full[p]
            if self._tc_in_str:
                if self._tc_esc:
                    self._tc_esc = False
                elif ch == "\\":
                    self._tc_esc = True
                elif ch == '"':
                    self._tc_in_str = False
            else:
                if ch == '"':
                    self._tc_in_str = True
                elif ch == "{":
                    self._tc_depth += 1
                elif ch == "}":
                    self._tc_depth -= 1
                    if self._tc_depth == 0:
                        p += 1
                        emit_end = p
                        self._tc_args_closed = True
                        break
            p += 1
        self._tc_scan_pos = p

        if emit_end > self._tc_emitted_pos:
            arg_delta = full[self._tc_emitted_pos : emit_end]
            self._tc_emitted_pos = emit_end
            self._tc_streamed_parts.append(arg_delta)
            self._append_tc_delta(
                tcs_out,
                {
                    "index": self._tc_idx,
                    "function": {"arguments": arg_delta},
                },
            )

    def _flush_active(self) -> Tuple[str, str, List[Dict[str, Any]]]:
        r_delta, c_delta = "", ""
        tcs_done: List[Dict[str, Any]] = []
        if self.state == "thinking":
            full = self.codec.tok.decode(self.block_ids, skip_special_tokens=False)
            if len(full) > self.emitted_text_len:
                r_delta = full[self.emitted_text_len:]
                self.reasoning_parts.append(r_delta)
        elif self.state == "text":
            full = self.codec.tok.decode(self.block_ids, skip_special_tokens=False)
            if len(full) > self.emitted_text_len:
                c_delta = full[self.emitted_text_len:]
                self.content_parts.append(c_delta)
        elif self.state == "tool_json":
            # Flush any final incremental argument characters before closing the block
            self._stream_tool_json_deltas(tcs_done, final=True)
            if self._tc_header_emitted and self._tc_args_start >= 0:
                args_str = "".join(self._tc_streamed_parts)
                self.tool_calls.append(
                    {
                        "id": self._tc_id,
                        "type": "function",
                        "function": {"name": self._tc_name, "arguments": args_str},
                    }
                )
            else:
                # Fallback for non-standard / malformed / non-object `"args"` payloads
                raw_json = self.codec.tok.decode(self.block_ids, skip_special_tokens=False).strip()
                hdr_name = self.codec.tok.decode(self.header_ids, skip_special_tokens=True).strip()
                fn_name = self._tc_name or hdr_name
                args_obj: Any = {}
                try:
                    parsed = json.loads(raw_json)
                    if isinstance(parsed, dict):
                        if isinstance(parsed.get("name"), str) and parsed["name"]:
                            fn_name = parsed["name"]
                        if "args" in parsed:
                            args_obj = parsed["args"]
                        elif "arguments" in parsed:
                            args_obj = parsed["arguments"]
                        else:
                            args_obj = {k: v for k, v in parsed.items() if k != "name"}
                except Exception as e:
                    sys.stderr.write(f"[inkd-server] tool JSON parse fallback ({e}): {raw_json[:200]!r}\n")
                    m = re.search(r'"name"\s*:\s*"([^"]+)"', raw_json)
                    if m and not fn_name:
                        fn_name = m.group(1)
                    args_obj = raw_json
                args_str = args_obj if isinstance(args_obj, str) else json.dumps(args_obj, separators=(",", ":"), ensure_ascii=False)
                if fn_name:
                    if self._tc_header_emitted:
                        idx = self._tc_idx
                        tc_id = self._tc_id
                        if args_str:
                            self._append_tc_delta(
                                tcs_done,
                                {"index": idx, "function": {"arguments": args_str}},
                            )
                    else:
                        idx = len(self.tool_calls)
                        tc_id = f"call_{self.req_id}_{idx}"
                        self._append_tc_delta(
                            tcs_done,
                            {
                                "index": idx,
                                "id": tc_id,
                                "type": "function",
                                "function": {"name": fn_name, "arguments": args_str},
                            },
                        )
                    self.tool_calls.append(
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {"name": fn_name, "arguments": args_str},
                        }
                    )
        self.state = "idle"
        self.header_ids = []
        self.block_ids = []
        self.emitted_text_len = 0
        self._reset_tc_state()
        return r_delta, c_delta, tcs_done

    def feed(self, token_ids: List[int]) -> Tuple[str, str, List[Dict[str, Any]]]:
        r_out: List[str] = []
        c_out: List[str] = []
        tcs_out: List[Dict[str, Any]] = []

        for tid in token_ids:
            sp = self.codec.special_by_id.get(tid)
            if sp == "<|content_model_end_sampling|>":
                rd, cd, tcs = self._flush_active()
                if rd:
                    r_out.append(rd)
                if cd:
                    c_out.append(cd)
                for tc in tcs:
                    self._append_tc_delta(tcs_out, tc)
                continue
            if sp == "<|end_message|>":
                rd, cd, tcs = self._flush_active()
                if rd:
                    r_out.append(rd)
                if cd:
                    c_out.append(cd)
                for tc in tcs:
                    self._append_tc_delta(tcs_out, tc)
                continue
            if sp == "<|message_model|>":
                if self.state != "idle":
                    rd, cd, tcs = self._flush_active()
                    if rd:
                        r_out.append(rd)
                    if cd:
                        c_out.append(cd)
                    for tc in tcs:
                        self._append_tc_delta(tcs_out, tc)
                self.header_ids = []
                continue
            if sp == "<|content_thinking|>":
                self.state = "thinking"
                self.block_ids = []
                self.emitted_text_len = 0
                continue
            if sp in ("<|content_text|>", "<|content_tool_error|>", "<|content_invoke_tool_text|>"):
                self.state = "text"
                self.block_ids = []
                self.emitted_text_len = 0
                continue
            if sp == "<|content_invoke_tool_json|>":
                self._begin_tool_json(tcs_out)
                continue

            if self.state == "idle":
                self.header_ids.append(tid)
            else:
                self.block_ids.append(tid)

        # Emit clean UTF-8 incremental text delta for active thinking/text block
        if self.state in ("thinking", "text") and self.block_ids:
            full = self.codec.tok.decode(self.block_ids, skip_special_tokens=False)
            # Hold back trailing replacement char if a multi-byte UTF-8 sequence is mid-token
            safe_end = len(full)
            if full.endswith("\ufffd"):
                safe_end -= 1
            if safe_end > self.emitted_text_len:
                delta = full[self.emitted_text_len:safe_end]
                self.emitted_text_len = safe_end
                if self.state == "thinking":
                    r_out.append(delta)
                    self.reasoning_parts.append(delta)
                else:
                    c_out.append(delta)
                    self.content_parts.append(delta)
        elif self.state == "tool_json" and self.block_ids:
            self._stream_tool_json_deltas(tcs_out, final=False)

        return "".join(r_out), "".join(c_out), tcs_out

    def finish(self) -> Tuple[str, str, List[Dict[str, Any]]]:
        return self._flush_active()


class PriorityLock:
    """Drop-in priority lock (lower priority number wins — Unix nice / s0ma convention; FIFO within same priority)."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._locked = False
        self._waiters: List[Tuple[int, int]] = []
        self._seq = 0

    def acquire(self, blocking: bool = True, timeout: float = -1.0, priority: int = 10) -> bool:
        with self._cond:
            if not self._locked and not self._waiters:
                self._locked = True
                return True
            if not blocking:
                return False
            self._seq += 1
            ticket = (int(priority), self._seq)
            heapq.heappush(self._waiters, ticket)
            deadline = (time.monotonic() + timeout) if (timeout is not None and timeout >= 0.0) else None
            try:
                while self._locked or self._waiters[0] != ticket:
                    if deadline is not None:
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            return False
                        self._cond.wait(rem)
                    else:
                        self._cond.wait()
                heapq.heappop(self._waiters)
                self._locked = True
                return True
            finally:
                if ticket in self._waiters:
                    self._waiters.remove(ticket)
                    heapq.heapify(self._waiters)
                    if not self._locked and self._waiters:
                        self._cond.notify_all()

    def release(self) -> None:
        with self._cond:
            if not self._locked:
                raise RuntimeError("release unlocked PriorityLock")
            self._locked = False
            self._cond.notify_all()

    def has_waiters(self) -> bool:
        with self._cond:
            return len(self._waiters) > 0

    def __enter__(self) -> "PriorityLock":
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()

    @contextmanager
    def prioritized(self, priority: int = 10) -> Iterator[None]:
        self.acquire(priority=priority)
        try:
            yield
        finally:
            self.release()


class WorkerClient:
    def __init__(self, worker_cmd: List[str], initial_adapter: str = ""):
        self.lock = PriorityLock()
        self.adapter_path = initial_adapter
        self.adapter_rank = 0
        self.steer_state: Dict[str, Any] = {"vec": "", "scale": 0.0, "l0": 12, "l1": 47, "mode": 0}
        # Hold GPU VRAM free on :8081 embed hot-swap proxy during worker startup so we pack all 8,010 VRAM experts!
        self._embed_hold_call("/internal/hold", {"seconds": 90.0})
        sys.stderr.write(f"[inkd-server] Starting worker: {' '.join(worker_cmd)}\n")
        sys.stderr.flush()
        try:
            self.proc = subprocess.Popen(
                worker_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=sys.stderr,
                text=True,
                bufsize=1,
            )
            assert self.proc.stdout is not None and self.proc.stdin is not None
            ready_line = self.proc.stdout.readline()
            if not ready_line.startswith("READY"):
                raise RuntimeError(f"inkd_worker failed to start; got: {ready_line!r}")
        finally:
            self._embed_hold_call("/internal/release", {})
        parts = ready_line.strip().split()
        self.max_context = int(parts[1]) if len(parts) > 1 else 65536
        self.hard_max_context = 1048576
        self.context_expansions = 0
        self.context_expansion_events: List[Dict[str, Any]] = []
        self.num_slots = int(parts[2]) if len(parts) > 2 else 1
        self.scratch_context = int(parts[3]) if len(parts) > 3 else 0
        self.elastic_bank1_max_slots = int(parts[4]) if len(parts) > 4 else 0
        self.elastic_bank1_init_ring = int(parts[5]) if len(parts) > 5 else 8192
        self.elastic_bank1_total_context = self.scratch_context if self.elastic_bank1_max_slots > 0 else 0
        self.model_fingerprint = 0
        self.adapter_fingerprint = 0
        if len(parts) > 6 and ":" in parts[6]:
            mfp_s, afp_s = parts[6].split(":", 1)
            try:
                self.model_fingerprint = int(mfp_s, 16)
                self.adapter_fingerprint = int(afp_s, 16)
            except ValueError:
                pass
        self.kv_init_context = int(parts[7]) if len(parts) > 7 else self.max_context
        self.batch_suffix_draft = False
        for i, arg in enumerate(worker_cmd):
            if arg == "--batch-suffix-draft" and i + 1 < len(worker_cmd):
                self.batch_suffix_draft = (
                    (self.num_slots > 1) or (self.elastic_bank1_max_slots > 0)
                ) and (str(worker_cmd[i + 1]).strip() not in ("0", "false", "False", ""))
        self._batch_slot_cache: List[List[int]] = [[] for _ in range(self.num_slots)]
        if self.elastic_bank1_max_slots > 0:
            sys.stderr.write(
                f"[inkd-server] Worker READY (max_context={self.max_context}, kv_init={self.kv_init_context}, "
                f"num_slots={self.num_slots}, elastic_bank1={self.elastic_bank1_max_slots}x"
                f"init={self.elastic_bank1_init_ring}/tot={self.elastic_bank1_total_context})\n"
            )
        else:
            sys.stderr.write(
                f"[inkd-server] Worker READY (max_context={self.max_context}, num_slots={self.num_slots}, "
                f"scratch_context={self.scratch_context})\n"
            )
        sys.stderr.flush()

    def maybe_expand_max_context(self, needed_pos: int, reason: str = "") -> int:
        """Dynamically raise `max_context` (with loud notification) when a request approaches the current tier.

        `inkd_worker` calls `ensure_kv_capacity(needed_pos)` on the fly, evicting cold EXL3 experts
        from VRAM to PinnedRAM and reallocating live KV slots seamlessly up to `hard_max_context` (1M).
        """
        if needed_pos <= self.max_context:
            return self.max_context
        if needed_pos > self.hard_max_context:
            raise RuntimeError(
                f"Context length {needed_pos} exceeds architectural hard ceiling {self.hard_max_context}"
            )
        old_lim = int(self.max_context)
        new_lim = max(65536, old_lim)
        while new_lim < needed_pos and new_lim < self.hard_max_context:
            if new_lim >= self.hard_max_context // 2:
                new_lim = self.hard_max_context
                break
            new_lim *= 2
        new_lim = min(self.hard_max_context, ((new_lim + 63) // 64) * 64)
        self.max_context = new_lim
        self.context_expansions += 1
        ev = {
            "ts": time.time(),
            "reason": str(reason or "dynamic"),
            "needed_pos": int(needed_pos),
            "old_max_context": old_lim,
            "new_max_context": new_lim,
        }
        self.context_expansion_events.append(ev)
        if len(self.context_expansion_events) > 32:
            self.context_expansion_events = self.context_expansion_events[-32:]
        sys.stderr.write(
            f"[inkd-server] [NOTIFY][DYNAMIC_CONTEXT_EXPAND] reason={reason} needed={needed_pos} "
            f"exceeded max_context={old_lim} -> dynamically expanding to {new_lim}\n"
        )
        sys.stderr.flush()
        return new_lim

    @staticmethod
    def _embed_hold_call(path: str, payload: dict) -> None:
        try:
            import urllib.request
            req = urllib.request.Request(
                f"http://127.0.0.1:8081{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                resp.read()
        except Exception:
            pass

    def invalidate_batch_slot_cache(self, slot: Optional[int] = None) -> None:
        if slot is None:
            self._batch_slot_cache = [[] for _ in range(self.num_slots)]
        elif 0 <= slot < self.num_slots:
            self._batch_slot_cache[slot] = []

    def close(self) -> None:
        if self.proc.poll() is None:
            acquired = self.lock.acquire(timeout=15.0, priority=-100)
            try:
                if acquired:
                    assert self.proc.stdin is not None
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=30)
                else:
                    self.proc.terminate()
                    self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
            finally:
                if acquired:
                    self.lock.release()

    def reload_adapter(self, adapter_path: str) -> Dict[str, Any]:
        """Hot-reload an L0..47 LoRA + router + AttnRes adapter inside `inkd_worker` and clear KV prefix cache."""
        clean_path = (adapter_path or "").strip()
        if "\n" in clean_path or "\r" in clean_path:
            raise ValueError("adapter_path must not contain newlines")
        with self.lock:
            self.invalidate_batch_slot_cache()
            assert self.proc.stdin is not None and self.proc.stdout is not None
            cmd = f"RELOAD_ADAPTER {clean_path}\n" if clean_path else "RELOAD_ADAPTER\n"
            self.proc.stdin.write(cmd)
            self.proc.stdin.flush()
            ln = self.proc.stdout.readline()
            if not ln:
                raise RuntimeError("inkd_worker exited unexpectedly during RELOAD_ADAPTER")
            ln = ln.strip()
            if ln.startswith("OK RELOADED "):
                parts = ln.split(maxsplit=4)
                rank = int(parts[2]) if len(parts) > 2 else 0
                reload_ms = float(parts[3]) if len(parts) > 3 else 0.0
                self.adapter_path = clean_path
                self.adapter_rank = rank
                self.invalidate_batch_slot_cache()
                if self.elastic_bank1_max_slots > 0:
                    try:
                        mfp, afp = self._get_kv_fingerprint_unlocked()
                        self.model_fingerprint = mfp
                        self.adapter_fingerprint = afp
                    except Exception:
                        pass
                return {
                    "status": "ok",
                    "adapter_path": clean_path,
                    "rank": rank,
                    "reload_ms": reload_ms,
                    "kv_cache_cleared": True,
                }
            if ln.startswith("ERR "):
                raise RuntimeError(ln[4:])
            raise RuntimeError(f"Unexpected RELOAD_ADAPTER response: {ln!r}")

    def evict_vram(self, target_free_bytes: int) -> Dict[str, Any]:
        """Evict cold VRAM expert chunks so an external GPU user (e.g. embed server) can borrow VRAM without clearing KV."""
        t0 = time.monotonic()
        with self.lock:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(f"EVICT_VRAM {max(0, int(target_free_bytes))}\n")
            self.proc.stdin.flush()
            ln = self.proc.stdout.readline()
            if not ln:
                raise RuntimeError("inkd_worker exited unexpectedly during EVICT_VRAM")
            ln = ln.strip()
            if ln.startswith("OK_EVICT "):
                parts = ln.split()
                self._vram_evicted = True
                return {
                    "status": "ok",
                    "freed_bytes": int(parts[1]),
                    "free_vram_bytes": int(parts[2]),
                    "vram_experts": int(parts[3]),
                    "nvme_experts": int(parts[4]),
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                }
            if ln.startswith("ERR "):
                raise RuntimeError(ln[4:])
            raise RuntimeError(f"Unexpected EVICT_VRAM response: {ln!r}")

    def _reclaim_vram_unlocked(self) -> Dict[str, Any]:
        t0 = time.monotonic()
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write("RECLAIM_VRAM\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during RECLAIM_VRAM")
        ln = ln.strip()
        if ln.startswith("OK_RECLAIM "):
            parts = ln.split()
            nvme_exp = int(parts[4])
            if nvme_exp == 0:
                self._vram_evicted = False
            return {
                "status": "ok",
                "reclaimed_bytes": int(parts[1]),
                "free_vram_bytes": int(parts[2]),
                "vram_experts": int(parts[3]),
                "nvme_experts": nvme_exp,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            }
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected RECLAIM_VRAM response: {ln!r}")

    def reclaim_vram(self) -> Dict[str, Any]:
        """Reclaim previously evicted VRAM expert chunks once external GPU user exits (restores ColdNVMe=0!)."""
        with self.lock:
            return self._reclaim_vram_unlocked()

    def set_mtp_draft_temp_scale(self, scale: float) -> Dict[str, Any]:
        with self.lock:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(f"SET_MTP_DRAFT_TEMP_SCALE {float(scale):.4f}\n")
            self.proc.stdin.flush()
            ln = self.proc.stdout.readline().strip()
            if ln.startswith("OK "):
                return {"status": "ok", "mtp_draft_temp_scale": float(ln.split()[1])}
            raise RuntimeError(f"SET_MTP_DRAFT_TEMP_SCALE failed: {ln!r}")

    def set_steer(
        self,
        scale: float,
        l0: Optional[int] = None,
        l1: Optional[int] = None,
        mode: Optional[int] = None,
    ) -> Dict[str, Any]:
        eff_l0 = int(self.steer_state["l0"] if l0 is None else l0)
        eff_l1 = int(self.steer_state["l1"] if l1 is None else l1)
        eff_mode = int(self.steer_state["mode"] if mode is None else mode)
        with self.lock:
            self.invalidate_batch_slot_cache()
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(f"SET_STEER {float(scale):.4f} {eff_l0} {eff_l1} {eff_mode}\n")
            self.proc.stdin.flush()
            ln = self.proc.stdout.readline().strip()
            if ln.startswith("OK "):
                parts = ln.split()
                self.steer_state = {
                    "vec": self.steer_state.get("vec", ""),
                    "scale": float(parts[1]),
                    "l0": int(parts[2]),
                    "l1": int(parts[3]),
                    "mode": int(parts[4]),
                }
                return {"status": "ok", **self.steer_state}
            if ln.startswith("ERR "):
                raise RuntimeError(ln[4:])
            raise RuntimeError(f"SET_STEER failed: {ln!r}")

    def save_kv_cache(self, path: str = "") -> Dict[str, Any]:
        clean = (path or "").strip()
        if "\n" in clean or "\r" in clean:
            raise ValueError("kv cache path must not contain newlines")
        with self.lock:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            cmd = f"SAVE_KV_CACHE {clean}\n" if clean else "SAVE_KV_CACHE\n"
            self.proc.stdin.write(cmd)
            self.proc.stdin.flush()
            ln = self.proc.stdout.readline().strip()
            if ln.startswith("OK_SAVE_KV "):
                parts = ln.split()
                return {
                    "status": "ok",
                    "saved": bool(int(parts[1])),
                    "pos": int(parts[2]),
                    "bytes": int(parts[3]),
                    "elapsed_ms": float(parts[4]),
                }
            if ln.startswith("ERR "):
                raise RuntimeError(ln[4:])
            raise RuntimeError(f"SAVE_KV_CACHE failed: {ln!r}")

    def _maybe_reclaim_before_generate_unlocked(self) -> None:
        if not getattr(self, "_vram_evicted", False):
            return
        try:
            import urllib.request
            req = urllib.request.Request(
                "http://127.0.0.1:8081/internal/yield",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                info = json.loads(resp.read().decode("utf-8", errors="replace"))
            if info.get("state") == "cold":
                self._reclaim_vram_unlocked()
        except Exception:
            # If embed proxy is offline or unreachable, still attempt reclaim cleanly.
            try:
                self._reclaim_vram_unlocked()
            except Exception:
                pass

    def _send_image_embeds_unlocked(
        self,
        image_spans: Optional[List[ImageSpan]],
        hidden_size: int = 4608,
    ) -> None:
        if not image_spans:
            return
        assert self.proc.stdin is not None and self.proc.stdout is not None
        shm_dir = "/dev/shm" if (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)) else tempfile.gettempdir()
        tmp_path = os.path.join(shm_dir, f"inkd_img_{os.getpid()}_{uuid.uuid4().hex}.bin")
        try:
            write_image_embeds_file(tmp_path, image_spans, hidden_size=hidden_size)
            self.proc.stdin.write(f"IMG_EMBEDS {tmp_path}\n")
            self.proc.stdin.flush()
            ln = self.proc.stdout.readline()
            if not ln:
                raise RuntimeError("inkd_worker exited unexpectedly during IMG_EMBEDS")
            ln = ln.strip()
            if ln.startswith("IMG_OK "):
                return
            if ln.startswith("ERR "):
                raise RuntimeError(ln[4:])
            raise RuntimeError(f"Unexpected IMG_EMBEDS response: {ln!r}")
        finally:
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except OSError:
                pass

    def _bank_open_unlocked(
        self,
        bank: int,
        prompt_ids: List[int],
        max_tokens: int,
        eos_id: int,
        temperature: float,
        top_p: float,
        seed: int,
        image_spans: Optional[List[ImageSpan]] = None,
        pin_ckpt: bool = False,
    ) -> Dict[str, Any]:
        self.invalidate_batch_slot_cache()
        self._maybe_reclaim_before_generate_unlocked()
        assert self.proc.stdin is not None and self.proc.stdout is not None
        if image_spans:
            self._send_image_embeds_unlocked(image_spans)
        if array.array("i").itemsize != 4:
            raise RuntimeError("BANK_OPEN_BIN requires 32-bit int array")
        hdr = (
            f"BANK_OPEN_BIN {int(bank)} {int(max_tokens)} {int(eos_id)} "
            f"{float(temperature):.4f} {float(top_p):.4f} {int(seed)} {len(prompt_ids)} {1 if pin_ckpt else 0}\n"
        )
        self.proc.stdin.write(hdr)
        self.proc.stdin.flush()
        arr = array.array("i", prompt_ids)
        if sys.byteorder != "little":
            arr.byteswap()
        self.proc.stdin.buffer.write(arr.tobytes())
        self.proc.stdin.buffer.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during BANK_OPEN_BIN")
        ln = ln.strip()
        if ln.startswith("BOPEN "):
            parts = ln.split()
            return {
                "bank": int(parts[1]),
                "prompt_len": int(parts[2]),
                "cached_n": int(parts[3]),
                "cache_src": parts[4],
                "n_prefill_toks": int(parts[5]),
            }
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected BANK_OPEN_BIN response: {ln!r}")

    def _bank_prefill_unlocked(self, bank: int, max_chunk: int) -> Tuple[Any, ...]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(f"BANK_PREFILL {int(bank)} {int(max_chunk)}\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during BANK_PREFILL")
        ln = ln.strip()
        if ln.startswith("BPROG "):
            p = ln.split()
            return ("BPROG", int(p[1]), int(p[2]), int(p[3]), int(p[4]), p[5], float(p[6]), int(p[7]))
        if ln.startswith("BPREFILL "):
            p = ln.split()
            return ("BPREFILL", int(p[1]), int(p[2]), int(p[3]), float(p[4]), int(p[5]), int(p[6]) != 0, p[7])
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected BANK_PREFILL response: {ln!r}")

    def _bank_step_unlocked(self, bank: int) -> Tuple[Any, ...]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(f"BANK_STEP {int(bank)}\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during BANK_STEP")
        ln = ln.strip()
        if ln.startswith("BTOK "):
            p = ln.split()
            tids = [] if p[7] == "-" else [int(x) for x in p[7].split(",") if x]
            return ("BTOK", int(p[1]), int(p[2]) != 0, p[3], int(p[4]), float(p[5]), int(p[6]), tids)
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected BANK_STEP response: {ln!r}")

    def _bank_abort_unlocked(self, bank: int) -> None:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(f"BANK_ABORT {int(bank)}\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during BANK_ABORT")
        ln = ln.strip()
        if ln.startswith("OK_ABORT "):
            return
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected BANK_ABORT response: {ln!r}")

    def generate_stream(
        self,
        prompt_ids: List[int],
        max_tokens: int,
        eos_id: int,
        temperature: float,
        top_p: float,
        seed: int,
        image_spans: Optional[List[ImageSpan]] = None,
        bank_pref: int = -1,
        pin_ckpt: bool = False,
        rl_rollout: bool = False,
    ):
        self.invalidate_batch_slot_cache()
        self._maybe_reclaim_before_generate_unlocked()
        assert self.proc.stdin is not None and self.proc.stdout is not None
        if image_spans:
            try:
                self._send_image_embeds_unlocked(image_spans)
            except Exception as e:
                yield ("ERR", str(e))
                return
        if array.array("i").itemsize == 4:
            hdr = (
                f"GEN_BIN {max_tokens} {eos_id} {temperature:.4f} {top_p:.4f} "
                f"{seed} {len(prompt_ids)} {int(bank_pref)} {1 if pin_ckpt else 0} {1 if rl_rollout else 0}\n"
            )
            self.proc.stdin.write(hdr)
            self.proc.stdin.flush()
            arr = array.array("i", prompt_ids)
            if sys.byteorder != "little":
                arr.byteswap()
            self.proc.stdin.buffer.write(arr.tobytes())
            self.proc.stdin.buffer.flush()
        else:
            csv_ids = ",".join(map(str, prompt_ids))
            cmd = f"GEN {max_tokens} {eos_id} {temperature:.4f} {top_p:.4f} {seed} {csv_ids}\n"
            self.proc.stdin.write(cmd)
            self.proc.stdin.flush()
        finished = False
        try:
            while True:
                ln = self.proc.stdout.readline()
                if not ln:
                    finished = True
                    yield ("ERR", "inkd_worker exited unexpectedly")
                    return
                ln = ln.strip()
                if ln.startswith("PREFILL_PROG "):
                    parts = ln.split()
                    if len(parts) >= 7:
                        yield (
                            "PREFILL_PROG",
                            int(parts[1]),
                            int(parts[2]),
                            int(parts[3]),
                            parts[4],
                            float(parts[5]),
                            int(parts[6]),
                        )
                elif ln.startswith("PREFILL "):
                    parts = ln.split()
                    yield ("PREFILL", int(parts[1]), int(parts[2]), float(parts[3]))
                elif ln.startswith("TOK_TEL "):
                    sec = ln[8:].split("|")
                    tids = [int(x) for x in sec[0].split(",") if x] if len(sec) > 0 and sec[0] else []
                    lps = [float(x) for x in sec[1].split(",") if x] if len(sec) > 1 and sec[1] else []
                    pls = [float(x) for x in sec[2].split(",") if x] if len(sec) > 2 and sec[2] else []
                    las = [int(x) for x in sec[3].split(",") if x] if len(sec) > 3 and sec[3] else []
                    yield ("TOK", tids, lps, pls, las)
                elif ln.startswith("TOK "):
                    tids = [int(x) for x in ln[4:].split(",") if x]
                    yield ("TOK", tids)
                elif ln.startswith("DONE "):
                    finished = True
                    parts = ln.split()
                    yield ("DONE", parts[1], int(parts[2]), float(parts[3]), int(parts[4]))
                    return
                elif ln.startswith("ERR "):
                    finished = True
                    yield ("ERR", ln[4:])
                    return
        finally:
            if not finished:
                # Caller exited early (e.g. HTTP client disconnect during prefill/decode):
                # drain stdout to DONE/ERR before releasing worker.lock so the worker pipe never desyncs!
                try:
                    while True:
                        ln = self.proc.stdout.readline()
                        if not ln:
                            break
                        s = ln.strip()
                        if s.startswith("DONE ") or s.startswith("ERR "):
                            break
                except Exception:
                    pass

    def _prefill_slot_unlocked(
        self,
        slot: int,
        token_ids: List[int],
        append: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
    ) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        csv_ids = ",".join(map(str, token_ids))
        cmd = f"PREFILL_SLOT {slot} {1 if append else 0} {temperature:.4f} {top_p:.4f} {seed} {csv_ids}\n"
        self.proc.stdin.write(cmd)
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during PREFILL_SLOT")
        ln = ln.strip()
        if ln.startswith("OK_PREFILL "):
            parts = ln.split()
            res: Dict[str, Any] = {
                "slot": int(parts[1]),
                "pos": int(parts[2]),
                "first_token_id": int(parts[3]),
                "logprob": float(parts[4]),
                "prefill_ms": float(parts[5]),
            }
            if len(parts) >= 8:
                res["p_loop"] = float(parts[6])
                res["loop_action"] = int(parts[7])
            return res
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected PREFILL_SLOT response: {ln!r}")

    def prefill_slot(
        self,
        slot: int,
        token_ids: List[int],
        append: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
    ) -> Dict[str, Any]:
        with self.lock:
            return self._prefill_slot_unlocked(slot, token_ids, append, temperature, top_p, seed)

    def _prefill_multi_unlocked(self, items: List[Dict[str, Any]]) -> Tuple[float, List[Dict[str, Any]]]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        parts_cmd = []
        for it in items:
            sl = int(it["slot"])
            ap = 1 if it.get("append", False) else 0
            tp = float(it.get("temperature", 0.0))
            pp = float(it.get("top_p", 1.0))
            sd = int(it.get("seed", 42))
            csv_ids = ",".join(map(str, it["token_ids"]))
            parts_cmd.append(f"{sl}:{ap}:{tp:.4f}:{pp:.4f}:{sd}:{csv_ids}")
        self.proc.stdin.write("PREFILL_MULTI " + " ".join(parts_cmd) + "\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during PREFILL_MULTI")
        ln = ln.strip()
        if ln.startswith("OK_PREFILL_MULTI "):
            toks = ln.split()
            pf_ms = float(toks[1])
            out: List[Dict[str, Any]] = []
            for tok in toks[2:]:
                f = tok.split(":")
                item: Dict[str, Any] = {
                    "slot": int(f[0]),
                    "pos": int(f[1]),
                    "first_token_id": int(f[2]),
                    "logprob": float(f[3]),
                    "prefill_ms": pf_ms,
                }
                if len(f) >= 6:
                    item["p_loop"] = float(f[4])
                    item["loop_action"] = int(f[5])
                out.append(item)
            return pf_ms, out
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected PREFILL_MULTI response: {ln!r}")

    def prefill_multi(self, items: List[Dict[str, Any]]) -> Tuple[float, List[Dict[str, Any]]]:
        with self.lock:
            return self._prefill_multi_unlocked(items)

    def _fork_slot_unlocked(self, src_slot: int, dst_slots: List[int]) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        dst_csv = ",".join(map(str, dst_slots))
        self.proc.stdin.write(f"FORK_SLOT {src_slot} {dst_csv}\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during FORK_SLOT")
        ln = ln.strip()
        if ln.startswith("OK_FORK "):
            parts = ln.split()
            return {
                "src_slot": int(parts[1]),
                "pos": int(parts[2]),
                "fork_ms": float(parts[3]),
            }
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected FORK_SLOT response: {ln!r}")

    def fork_slot(self, src_slot: int, dst_slots: List[int]) -> Dict[str, Any]:
        with self.lock:
            return self._fork_slot_unlocked(src_slot, dst_slots)

    def _prefill_fork_unlocked(
        self,
        src_slot: int,
        token_ids: List[int],
        targets: List[Dict[str, Any]],
    ) -> Tuple[float, float, List[Dict[str, Any]]]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        csv_ids = ",".join(map(str, token_ids))
        tparts = []
        for it in targets:
            sl = int(it["slot"])
            tp = float(it.get("temperature", 0.0))
            pp = float(it.get("top_p", 1.0))
            sd = int(it.get("seed", 42))
            tparts.append(f"{sl}:{tp:.4f}:{pp:.4f}:{sd}")
        self.proc.stdin.write(f"PREFILL_FORK {int(src_slot)}:{csv_ids} " + " ".join(tparts) + "\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during PREFILL_FORK")
        ln = ln.strip()
        if ln.startswith("OK_PREFILL_FORK "):
            toks = ln.split()
            pf_ms = float(toks[1])
            fork_ms = float(toks[2])
            out: List[Dict[str, Any]] = []
            for tok in toks[3:]:
                f = tok.split(":")
                item: Dict[str, Any] = {
                    "slot": int(f[0]),
                    "pos": int(f[1]),
                    "first_token_id": int(f[2]),
                    "logprob": float(f[3]),
                    "prefill_ms": pf_ms,
                    "fork_ms": fork_ms,
                }
                if len(f) >= 6:
                    item["p_loop"] = float(f[4])
                    item["loop_action"] = int(f[5])
                out.append(item)
            return pf_ms, fork_ms, out
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected PREFILL_FORK response: {ln!r}")

    def prefill_fork(
        self,
        src_slot: int,
        token_ids: List[int],
        targets: List[Dict[str, Any]],
    ) -> Tuple[float, float, List[Dict[str, Any]]]:
        with self.lock:
            return self._prefill_fork_unlocked(src_slot, token_ids, targets)

    def _step_mixed_unlocked(self, items: List[Dict[str, Any]]) -> Tuple[float, List[Dict[str, Any]]]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        parts_cmd = []
        for it in items:
            sl = int(it["slot"])
            md = str(it["mode"])
            tp = float(it.get("temperature", 0.0))
            pp = float(it.get("top_p", 1.0))
            sd = int(it.get("seed", 42))
            csv_ids = ",".join(map(str, it["token_ids"]))
            parts_cmd.append(f"{sl}:{md}:{tp:.4f}:{pp:.4f}:{sd}:{csv_ids}")
        self.proc.stdin.write("STEP_MIXED " + " ".join(parts_cmd) + "\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during STEP_MIXED")
        ln = ln.strip()
        if ln.startswith("OK_MIXED "):
            toks = ln.split()
            ms = float(toks[1])
            out: List[Dict[str, Any]] = []
            for tok in toks[2:]:
                f = tok.split(":")
                item: Dict[str, Any] = {
                    "slot": int(f[0]),
                    "pos": int(f[1]),
                    "sampled": (int(f[2]) != 0),
                    "next_token_id": int(f[3]),
                    "logprob": float(f[4]),
                    "step_ms": ms,
                }
                if len(f) >= 7:
                    item["p_loop"] = float(f[5])
                    item["loop_action"] = int(f[6])
                out.append(item)
            return ms, out
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected STEP_MIXED response: {ln!r}")

    def step_mixed(self, items: List[Dict[str, Any]]) -> Tuple[float, List[Dict[str, Any]]]:
        with self.lock:
            return self._step_mixed_unlocked(items)

    @staticmethod
    def _parse_batch_spec_response(ln: str, cmd_name: str) -> List[Dict[str, Any]]:
        if ln.startswith("TOK_BATCH_SPEC"):
            out: List[Dict[str, Any]] = []
            for tok in ln.split()[1:]:
                f = tok.split(":")
                sl = int(f[0])
                tids = [int(x) for x in f[2].split(",") if x] if len(f) > 2 and f[2] else []
                lps = [float(x) for x in f[3].split(",") if x] if len(f) > 3 and f[3] else []
                item: Dict[str, Any] = {
                    "slot": sl,
                    "token_ids": tids,
                    "logprobs": lps,
                }
                if len(f) >= 6:
                    item["p_loops"] = [float(x) for x in f[4].split(",") if x] if f[4] else []
                    item["loop_actions"] = [int(x) for x in f[5].split(",") if x] if f[5] else []
                out.append(item)
            return out
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected {cmd_name} response: {ln!r}")

    def _step_batch_spec_unlocked(
        self,
        items: List[Dict[str, Any]],
        eos_id: int,
    ) -> List[Dict[str, Any]]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        parts_cmd = []
        for it in items:
            sl = int(it["slot"])
            tk = int(it["token_id"])
            tp = float(it.get("temperature", 0.0))
            pp = float(it.get("top_p", 1.0))
            sd = int(it.get("seed", 42))
            me = int(it.get("max_emit", 1000000))
            parts_cmd.append(f"{sl}:{tk}:{tp:.4f}:{pp:.4f}:{sd}:{me}")
        self.proc.stdin.write(f"STEP_BATCH_SPEC {int(eos_id)} " + " ".join(parts_cmd) + "\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during STEP_BATCH_SPEC")
        return self._parse_batch_spec_response(ln.strip(), "STEP_BATCH_SPEC")

    def step_batch_spec(self, items: List[Dict[str, Any]], eos_id: int) -> List[Dict[str, Any]]:
        with self.lock:
            return self._step_batch_spec_unlocked(items, eos_id)

    def _step_batch_n_unlocked(
        self,
        items: List[Dict[str, Any]],
        max_steps: int,
        eos_id: int,
    ) -> List[Dict[str, Any]]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        parts_cmd = []
        for it in items:
            sl = int(it["slot"])
            tk = int(it["token_id"])
            tp = float(it.get("temperature", 0.0))
            pp = float(it.get("top_p", 1.0))
            sd = int(it.get("seed", 42))
            me = int(it.get("max_emit", 1000000))
            parts_cmd.append(f"{sl}:{tk}:{tp:.4f}:{pp:.4f}:{sd}:{me}")
        self.proc.stdin.write(f"STEP_BATCH_N {int(max_steps)} {int(eos_id)} " + " ".join(parts_cmd) + "\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during STEP_BATCH_N")
        return self._parse_batch_spec_response(ln.strip(), "STEP_BATCH_N")

    def step_batch_n(self, items: List[Dict[str, Any]], max_steps: int, eos_id: int) -> List[Dict[str, Any]]:
        with self.lock:
            return self._step_batch_n_unlocked(items, max_steps, eos_id)

    def _step_batch_unlocked(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        parts_cmd = []
        for it in items:
            sl = int(it["slot"])
            tk = int(it["token_id"])
            tp = float(it.get("temperature", 0.0))
            pp = float(it.get("top_p", 1.0))
            sd = int(it.get("seed", 42))
            parts_cmd.append(f"{sl}:{tk}:{tp:.4f}:{pp:.4f}:{sd}")
        self.proc.stdin.write("STEP_BATCH " + " ".join(parts_cmd) + "\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during STEP_BATCH")
        ln = ln.strip()
        if ln.startswith("TOK_BATCH"):
            out: List[Dict[str, Any]] = []
            for tok in ln.split()[1:]:
                f = tok.split(":")
                item: Dict[str, Any] = {
                    "slot": int(f[0]),
                    "next_token_id": int(f[1]),
                    "logprob": float(f[2]),
                }
                if len(f) >= 5:
                    item["p_loop"] = float(f[3])
                    item["loop_action"] = int(f[4])
                out.append(item)
            return out
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected STEP_BATCH response: {ln!r}")

    def step_batch(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        with self.lock:
            return self._step_batch_unlocked(items)

    def _free_slot_unlocked(self, slot: int) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(f"FREE_SLOT {slot}\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during FREE_SLOT")
        ln = ln.strip()
        if ln == "OK":
            return {"status": "ok", "slot": slot}
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected FREE_SLOT response: {ln!r}")

    def free_slot(self, slot: int) -> Dict[str, Any]:
        with self.lock:
            return self._free_slot_unlocked(slot)

    def _shrink_kv_unlocked(self) -> Dict[str, Any]:
        self.invalidate_batch_slot_cache()
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write("SHRINK_KV\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during SHRINK_KV")
        ln = ln.strip()
        if ln.startswith("OK_SHRINK"):
            parts = ln.split()
            return {
                "shrunk": (int(parts[1]) != 0) if len(parts) > 1 else False,
                "global_ring": int(parts[2]) if len(parts) > 2 else self.max_context,
                "vram_experts": int(parts[3]) if len(parts) > 3 else 0,
            }
        if ln == "OK":
            return {"shrunk": True, "global_ring": self.max_context, "vram_experts": 0}
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected SHRINK_KV response: {ln!r}")

    def try_shrink_kv_if_idle(self) -> Optional[Dict[str, Any]]:
        if not self.lock.acquire(blocking=False):
            return None
        try:
            return self._shrink_kv_unlocked()
        finally:
            self.lock.release()

    def _get_kv_fingerprint_unlocked(self) -> Tuple[int, int]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write("KV_FINGERPRINT\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during KV_FINGERPRINT")
        ln = ln.strip()
        if ln.startswith("OK_FINGERPRINT "):
            p = ln.split()
            mfp = int(p[1], 16)
            afp = int(p[2], 16)
            self.model_fingerprint = mfp
            self.adapter_fingerprint = afp
            return mfp, afp
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected KV_FINGERPRINT response: {ln!r}")

    def get_kv_fingerprint(self) -> Tuple[int, int]:
        with self.lock:
            return self._get_kv_fingerprint_unlocked()

    def _promote_vram_unlocked(self, budget_bytes: int = 0) -> Dict[str, Any]:
        t0 = time.monotonic()
        assert self.proc.stdin is not None and self.proc.stdout is not None
        cmd = f"PROMOTE_VRAM {int(budget_bytes)}\n" if budget_bytes > 0 else "PROMOTE_VRAM\n"
        self.proc.stdin.write(cmd)
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during PROMOTE_VRAM")
        ln = ln.strip()
        if ln.startswith("OK_PROMOTE "):
            p = ln.split()
            return {
                "status": "ok",
                "promoted_bytes": int(p[1]),
                "free_vram_bytes": int(p[2]),
                "vram_experts": int(p[3]),
                "nvme_experts": int(p[4]),
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            }
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected PROMOTE_VRAM response: {ln!r}")

    def promote_vram(self, budget_bytes: int = 0) -> Dict[str, Any]:
        with self.lock:
            return self._promote_vram_unlocked(budget_bytes)

    def _elastic_alloc_slot_unlocked(self, slot: int, min_ring: int = 0) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(f"ELASTIC_ALLOC_SLOT {int(slot)} {int(min_ring)}\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during ELASTIC_ALLOC_SLOT")
        ln = ln.strip()
        if ln.startswith("OK_ELASTIC_ALLOC "):
            p = ln.split()
            return {
                "slot": int(p[1]),
                "ring": int(p[2]),
                "allocated_slots": int(p[3]),
                "total_ring_tokens": int(p[4]),
                "evicted_bytes": int(p[5]),
                "vram_experts": int(p[6]),
            }
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected ELASTIC_ALLOC_SLOT response: {ln!r}")

    def _set_slot_halt_unlocked(self, bank: int, slot: int, mode: int) -> None:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(f"SET_SLOT_HALT {int(bank)} {int(slot)} {int(mode)}\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during SET_SLOT_HALT")
        ln = ln.strip()
        if ln.startswith("OK_SLOT_HALT "):
            return
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected SET_SLOT_HALT response: {ln!r}")

    def _elastic_free_slot_unlocked(self, slot: int, promote: bool = False) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(f"ELASTIC_FREE_SLOT {int(slot)} {1 if promote else 0}\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during ELASTIC_FREE_SLOT")
        ln = ln.strip()
        if ln.startswith("OK_ELASTIC_FREE "):
            p = ln.split()
            return {
                "slot": int(p[1]),
                "allocated_slots": int(p[2]),
                "total_ring_tokens": int(p[3]),
                "promoted_bytes": int(p[4]),
                "vram_experts": int(p[5]),
            }
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected ELASTIC_FREE_SLOT response: {ln!r}")

    def _elastic_reclaim_all_unlocked(self) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write("ELASTIC_RECLAIM_ALL\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during ELASTIC_RECLAIM_ALL")
        ln = ln.strip()
        if ln.startswith("OK_ELASTIC_RECLAIM "):
            p = ln.split()
            return {
                "freed_slots": int(p[1]),
                "promoted_bytes": int(p[2]),
                "vram_experts": int(p[3]),
                "nvme_experts": int(p[4]),
            }
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected ELASTIC_RECLAIM_ALL response: {ln!r}")

    def _elastic_status_unlocked(self) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write("ELASTIC_STATUS\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during ELASTIC_STATUS")
        ln = ln.strip()
        if ln.startswith("OK_ELASTIC_STATUS "):
            p = ln.split()
            rings = [] if len(p) <= 9 or p[9] == "-" else [int(x) for x in p[9].split(",") if x]
            return {
                "allocated_slots": int(p[1]),
                "total_ring_tokens": int(p[2]),
                "max_total_context": int(p[3]),
                "scale_ups": int(p[4]),
                "scale_downs": int(p[5]),
                "evicted_bytes": int(p[6]),
                "promoted_bytes": int(p[7]),
                "vram_experts": int(p[8]),
                "slot_rings": rings,
            }
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected ELASTIC_STATUS response: {ln!r}")

    def _save_slot_kv_unlocked(self, slot: int, path: str) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(f"SAVE_SLOT_KV {int(slot)} {path}\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during SAVE_SLOT_KV")
        ln = ln.strip()
        if ln.startswith("OK_SAVE_SLOT_KV "):
            p = ln.split()
            return {
                "slot": int(p[1]),
                "pos": int(p[2]),
                "bytes": int(p[3]),
                "elapsed_ms": float(p[4]),
            }
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected SAVE_SLOT_KV response: {ln!r}")

    def _load_slot_kv_unlocked(self, slot: int, path: str, min_ring: int = 0) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(f"LOAD_SLOT_KV {int(slot)} {int(min_ring)} {path}\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError("inkd_worker exited unexpectedly during LOAD_SLOT_KV")
        ln = ln.strip()
        if ln.startswith("OK_LOAD_SLOT_KV "):
            p = ln.split()
            return {
                "status": "ok",
                "slot": int(p[1]),
                "pos": int(p[2]),
                "ring": int(p[3]),
                "bytes": int(p[4]),
                "elapsed_ms": float(p[5]),
            }
        if ln.startswith("ERR_STALE_KV "):
            return {"status": "stale", "reason": ln[13:]}
        if ln.startswith("ERR "):
            raise RuntimeError(ln[4:])
        raise RuntimeError(f"Unexpected LOAD_SLOT_KV response: {ln!r}")

    def generate_batch(
        self,
        prompt_ids: List[int],
        G: int,
        max_tokens: int,
        eos_id: int,
        temperature: float,
        top_p: float,
        seeds: List[int],
        image_spans: Optional[List[ImageSpan]] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            self.invalidate_batch_slot_cache()
            assert self.proc.stdin is not None and self.proc.stdout is not None
            if image_spans:
                self._send_image_embeds_unlocked(image_spans)
            seeds_csv = ",".join(map(str, seeds))
            csv_ids = ",".join(map(str, prompt_ids))
            cmd = f"GEN_BATCH {G} {max_tokens} {eos_id} {temperature:.4f} {top_p:.4f} {seeds_csv} {csv_ids}\n"
            self.proc.stdin.write(cmd)
            self.proc.stdin.flush()
            prefill_toks = len(prompt_ids)
            cached_toks = 0
            delta_toks = len(prompt_ids)
            prefill_ms = 0.0
            fork_ms = 0.0
            decode_ms = 0.0
            agg_tok_s = 0.0
            slots_out: List[Dict[str, Any]] = []
            while True:
                ln = self.proc.stdout.readline()
                if not ln:
                    raise RuntimeError("inkd_worker exited unexpectedly during GEN_BATCH")
                ln = ln.strip()
                if ln.startswith("PREFILL_BATCH "):
                    p = ln.split()
                    prefill_toks = int(p[1])
                    prefill_ms = float(p[2])
                    fork_ms = float(p[3])
                    for kv in p[4:]:
                        if kv.startswith("cached_tok="):
                            cached_toks = int(kv.split("=", 1)[1])
                        elif kv.startswith("delta_tok="):
                            delta_toks = int(kv.split("=", 1)[1])
                elif ln.startswith("SLOT_BATCH "):
                    p = ln.split()
                    slot_id = int(p[1])
                    reason = p[2]
                    tids = [int(x) for x in p[4].split(",") if x] if len(p) > 4 else []
                    lps = [float(x) for x in p[5].split(",") if x] if len(p) > 5 else []
                    slots_out.append({
                        "slot": slot_id,
                        "finish_reason": reason,
                        "token_ids": tids,
                        "logprobs": lps,
                    })
                elif ln.startswith("DONE_BATCH "):
                    p = ln.split()
                    decode_ms = float(p[3])
                    agg_tok_s = float(p[4])
                    ms_per_step = float(p[5]) if len(p) > 5 else 0.0
                    vram_hit_pct = float(p[6]) if len(p) > 6 else 0.0
                    avg_cold_misses = float(p[7]) if len(p) > 7 else 0.0
                    avg_active_slots = float(p[8]) if len(p) > 8 else float(G)
                    return {
                        "prompt_tokens": prefill_toks,
                        "cached_prompt_tokens": cached_toks,
                        "delta_prompt_tokens": delta_toks,
                        "prefill_ms": prefill_ms,
                        "fork_ms": fork_ms,
                        "decode_ms": decode_ms,
                        "agg_tok_s": agg_tok_s,
                        "ms_per_step": ms_per_step,
                        "vram_hit_pct": vram_hit_pct,
                        "avg_cold_misses_per_layer": avg_cold_misses,
                        "avg_active_slots": avg_active_slots,
                        "slots": slots_out,
                    }
                elif ln.startswith("ERR "):
                    raise RuntimeError(ln[4:])


class _CBRequest:
    __slots__ = (
        "prompt_ids",
        "max_tokens",
        "eos_id",
        "temperature",
        "top_p",
        "seed",
        "stochastic_halt",
        "disable_spec",
        "out_q",
        "cancelled",
        "slot",
        "cur_tok",
        "cur_pos",
        "emitted_count",
        "t_dec0",
    )

    def __init__(
        self,
        prompt_ids: List[int],
        max_tokens: int,
        eos_id: int,
        temperature: float,
        top_p: float,
        seed: int,
        stochastic_halt: bool = False,
        disable_spec: bool = False,
    ) -> None:
        self.prompt_ids = prompt_ids
        self.max_tokens = max_tokens
        self.eos_id = eos_id
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self.stochastic_halt = bool(stochastic_halt)
        self.disable_spec = bool(disable_spec)
        self.out_q: "queue.Queue[Tuple[Any, ...]]" = queue.Queue()
        self.cancelled = False
        self.slot = -1
        self.cur_tok = 0
        self.cur_pos = 0
        self.emitted_count = 0
        self.t_dec0 = 0.0


class ContinuousBatchScheduler:
    """Continuous batching + multi-turn prefix-affinity scheduler across worker slots 0..num_slots-1.

    - Admits arriving `/v1/chat/completions` requests onto free slots, preferring the warm slot whose
      cached token prefix is the longest exact strict prefix of the incoming prompt (`cached_tok > 0`).
    - Batches multiple newly admitted requests into a single `PREFILL_MULTI` 48L EXL3 sweep.
    - Runs continuous `STEP_BATCH` decoding, immediately refilling any slot that emits EOS or hits
      `max_tokens` while keeping finished slots' KV prefix caches warm for follow-up turns.
    - Coordinates cleanly with exclusive endpoints (`/v1/reload_adapter`, `/v1/batch_completions`,
      `/v1/rl_rollout_batch`, `n > 1`, `/v1/slots/*`) via `exclusive_session()`.
    """

    def __init__(
        self,
        worker: Any,
        coalesce_ms: float = 2.0,
        mixed_budget: int = 512,
        shared_prefix_min: int = 256,
        batch_suffix_draft: Optional[bool] = None,
    ) -> None:
        self.worker = worker
        self.num_slots = int(worker.num_slots)
        self.coalesce_s = max(0.0, float(coalesce_ms) / 1000.0)
        self.mixed_budget = max(0, int(mixed_budget))
        self.shared_prefix_min = max(16, int(shared_prefix_min))
        self.batch_suffix_draft = (
            bool(getattr(worker, "batch_suffix_draft", False))
            if batch_suffix_draft is None
            else bool(batch_suffix_draft)
        )
        self._cond = threading.Condition()
        self._pending: List[_CBRequest] = []
        self._active: Dict[int, _CBRequest] = {}
        self._prefilling: Dict[int, Dict[str, Any]] = {}
        self._slot_cache: List[List[int]] = [[] for _ in range(self.num_slots)]
        self._slot_last_used: List[int] = [0 for _ in range(self.num_slots)]
        self._lru_tick = 0
        self._exclusive_waiters = 0
        self._exclusive_active = False
        self._in_worker = False
        self._stopped = False

        # Live telemetry counters
        self.stats: Dict[str, Any] = {
            "total_requests": 0,
            "total_prefill_multi_calls": 0,
            "total_prefill_single_calls": 0,
            "total_prefill_multi_batched_reqs": 0,
            "total_prefill_fork_calls": 0,
            "total_fork_slot_ops": 0,
            "total_fork_saved_tokens": 0,
            "total_step_mixed_calls": 0,
            "total_mixed_prefill_tokens": 0,
            "total_step_batches": 0,
            "total_active_slot_steps": 0,
            "total_spec_steps": 0,
            "total_spec_tokens_emitted": 0,
            "max_concurrent_active_slots": 0,
            "total_prefix_cache_hits": 0,
            "total_cached_prompt_tokens": 0,
        }

        self._thread = threading.Thread(target=self._run_loop, name="inkd-cb-scheduler", daemon=True)
        self._thread.start()

    def close(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        self._thread.join(timeout=5.0)

    def invalidate_cache(self, slot: Optional[int] = None) -> None:
        with self._cond:
            if slot is None:
                for s in range(self.num_slots):
                    self._slot_cache[s] = []
                    self._slot_last_used[s] = 0
            elif 0 <= slot < self.num_slots:
                self._slot_cache[slot] = []
                self._slot_last_used[slot] = 0

    @contextmanager
    def exclusive_session(self, invalidate_all: bool = False) -> Iterator[None]:
        """Drain active decode & prefilling slots and pause admission while an exclusive command uses the worker."""
        with self._cond:
            self._exclusive_waiters += 1
            self._cond.notify_all()
            while self._active or self._prefilling or self._in_worker or self._exclusive_active:
                self._cond.wait()
            self._exclusive_active = True
        try:
            yield
        finally:
            with self._cond:
                if invalidate_all:
                    for s in range(self.num_slots):
                        self._slot_cache[s] = []
                        self._slot_last_used[s] = 0
                self._exclusive_active = False
                self._exclusive_waiters -= 1
                self._cond.notify_all()

    def snapshot_stats(self) -> Dict[str, Any]:
        with self._cond:
            out = dict(self.stats)
            out["active_slots"] = len(self._active)
            out["prefilling_slots"] = len(self._prefilling)
            out["pending_requests"] = len(self._pending)
            steps = out["total_step_batches"]
            out["avg_active_slots"] = (out["total_active_slot_steps"] / steps) if steps > 0 else 0.0
            return out

    def submit_stream(
        self,
        prompt_ids: List[int],
        max_tokens: int,
        eos_id: int,
        temperature: float,
        top_p: float,
        seed: int,
        stochastic_halt: bool = False,
        disable_spec: bool = False,
    ):
        req = _CBRequest(
            prompt_ids, max_tokens, eos_id, temperature, top_p, seed,
            stochastic_halt=stochastic_halt, disable_spec=disable_spec,
        )
        with self._cond:
            self.stats["total_requests"] += 1
            self._pending.append(req)
            self._cond.notify_all()
        try:
            while True:
                ev = req.out_q.get()
                yield ev
                if ev[0] in ("DONE", "ERR"):
                    return
        finally:
            with self._cond:
                req.cancelled = True
                if req in self._pending:
                    self._pending.remove(req)
                self._cond.notify_all()

    def _assign_pending_locked(self) -> List[Tuple[_CBRequest, int, bool, List[int], int]]:
        """Match pending requests to free slots using optimal greedy longest strict prefix affinity."""
        free_slots = [s for s in range(self.num_slots) if s not in self._active and s not in self._prefilling]
        if not free_slots or not self._pending:
            return []

        n_admit = min(len(free_slots), len(self._pending))
        cand_reqs = self._pending[:n_admit]
        self._pending = self._pending[n_admit:]

        assigned_req_idx: set = set()
        used_slots: set = set()
        plan: List[Tuple[_CBRequest, int, bool, List[int], int]] = []

        # Pass 1: Greedy longest exact strict prefix match (0 < cached_len < len(prompt))
        matches: List[Tuple[int, int, int, int]] = []  # (match_len, lru_tick, req_idx, slot)
        for ri, req in enumerate(cand_reqs):
            plen = len(req.prompt_ids)
            for s in free_slots:
                cvec = self._slot_cache[s]
                clen = len(cvec)
                if 0 < clen < plen and req.prompt_ids[:clen] == cvec:
                    matches.append((clen, self._slot_last_used[s], ri, s))
        matches.sort(key=lambda x: (x[0], x[1]), reverse=True)
        for clen, _lru, ri, s in matches:
            if ri in assigned_req_idx or s in used_slots:
                continue
            assigned_req_idx.add(ri)
            used_slots.add(s)
            req = cand_reqs[ri]
            plan.append((req, s, True, req.prompt_ids[clen:], clen))

        # Pass 2: Assign remaining requests to coldest free slots (empty slots first, then LRU warm slots)
        rem_slots = [s for s in free_slots if s not in used_slots]
        rem_slots.sort(key=lambda s: (1 if len(self._slot_cache[s]) > 0 else 0, self._slot_last_used[s], s))
        for ri, req in enumerate(cand_reqs):
            if ri in assigned_req_idx:
                continue
            s = rem_slots.pop(0)
            used_slots.add(s)
            plan.append((req, s, False, req.prompt_ids, 0))

        return plan

    def _run_loop(self) -> None:
        can_mixed = (self.mixed_budget > 0) and hasattr(self.worker, "_step_mixed_unlocked")
        while True:
            admit_plan: List[Tuple[_CBRequest, int, bool, List[int], int]] = []
            step_batch_reqs: List[Tuple[int, _CBRequest]] = []
            mixed_decode_reqs: List[Tuple[int, _CBRequest]] = []
            mixed_pf_slices: List[Dict[str, Any]] = []

            with self._cond:
                # Prune any cancelled active or prefilling requests before scheduling
                for sl in list(self._active.keys()):
                    if self._active[sl].cancelled:
                        self._active.pop(sl, None)
                for sl in list(self._prefilling.keys()):
                    if self._prefilling[sl]["req"].cancelled:
                        self._prefilling.pop(sl, None)

                while not self._stopped and (
                    self._exclusive_active
                    or (
                        not self._active
                        and not self._prefilling
                        and (not self._pending or self._exclusive_waiters > 0)
                    )
                ):
                    self._cond.wait()
                if self._stopped:
                    return

                # Optional brief coalesce when cold-starting from idle so concurrent burst hits 1 PREFILL_MULTI / FORK_SLOT
                if (
                    self.coalesce_s > 0.0
                    and not self._active
                    and not self._prefilling
                    and self._exclusive_waiters == 0
                    and 0 < len(self._pending) < self.num_slots
                ):
                    deadline = time.monotonic() + self.coalesce_s
                    while (
                        not self._stopped
                        and self._exclusive_waiters == 0
                        and len(self._pending) < self.num_slots
                    ):
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            break
                        self._cond.wait(timeout=rem)
                    if self._stopped:
                        return

                # B1: When active decode slots (or mid-flight mixed prefills) exist, piggyback arriving
                # prefill/tool-delta chunks onto STEP_MIXED instead of halting active decoders!
                if can_mixed and (self._active or self._prefilling):
                    if (
                        self._exclusive_waiters == 0
                        and self._pending
                        and (len(self._active) + len(self._prefilling)) < self.num_slots
                    ):
                        new_admits = self._assign_pending_locked()
                        for req, slot, append, delta, cached_tok in new_admits:
                            need_c = len(req.prompt_ids) + 4096
                            if need_c >= self.worker.max_context:
                                try:
                                    self.worker.maybe_expand_max_context(need_c, reason="cb_mixed_admit")
                                except Exception as ex_c:
                                    req.out_q.put(("ERR", str(ex_c)))
                                    continue
                            self._prefilling[slot] = {
                                    "req": req,
                                    "slot": slot,
                                    "append": append,
                                    "delta": delta,
                                    "offset": 0,
                                    "cached_tok": cached_tok,
                                    "pf_ms_acc": 0.0,
                                }

                    if self._prefilling:
                        mixed_decode_reqs = sorted(self._active.items(), key=lambda kv: kv[0])
                        rem_budget = max(1, self.mixed_budget - len(mixed_decode_reqs))
                        # Shortest remaining prefill/tool-delta first for minimum TTFT!
                        pf_ordered = sorted(
                            self._prefilling.values(),
                            key=lambda st: (len(st["delta"]) - st["offset"], st["slot"]),
                        )
                        for st in pf_ordered:
                            if rem_budget <= 0:
                                break
                            off = st["offset"]
                            rem_toks = len(st["delta"]) - off
                            if rem_toks <= 0:
                                continue
                            take = min(rem_toks, rem_budget)
                            base_append = st["append"] if (off == 0) else True
                            is_last = (off + take == len(st["delta"]))
                            if not base_append:
                                mode = "P" if is_last else "p"
                            else:
                                mode = "A" if is_last else "a"
                            mixed_pf_slices.append({
                                "st": st,
                                "slot": st["slot"],
                                "mode": mode,
                                "base_append": base_append,
                                "is_last": is_last,
                                "offset": off,
                                "tokens": st["delta"][off : off + take],
                            })
                            rem_budget -= take
                    elif self._active:
                        step_batch_reqs = sorted(self._active.items(), key=lambda kv: kv[0])
                else:
                    # Cold-start burst (or worker without STEP_MIXED): admit via B2 FORK_SLOT / PREFILL_MULTI
                    if self._exclusive_waiters == 0 and self._pending and len(self._active) < self.num_slots:
                        admit_plan = self._assign_pending_locked()

                    if not admit_plan and self._active:
                        step_batch_reqs = sorted(self._active.items(), key=lambda kv: kv[0])

                if admit_plan or step_batch_reqs or mixed_pf_slices:
                    self._in_worker = True

            if mixed_pf_slices:
                self._execute_mixed(mixed_decode_reqs, mixed_pf_slices)
                with self._cond:
                    self._in_worker = False
                    self._cond.notify_all()
                continue

            if admit_plan:
                self._execute_admit(admit_plan)
                with self._cond:
                    self._in_worker = False
                    self._cond.notify_all()
                continue

            if step_batch_reqs:
                self._execute_step(step_batch_reqs)
                with self._cond:
                    self._in_worker = False
                    self._cond.notify_all()

    def _execute_mixed(
        self,
        decode_reqs: List[Tuple[int, _CBRequest]],
        pf_slices: List[Dict[str, Any]],
    ) -> None:
        mixed_items: List[Dict[str, Any]] = []
        for slot, req in decode_reqs:
            mixed_items.append({
                "slot": slot,
                "mode": "D",
                "temperature": req.temperature,
                "top_p": req.top_p,
                "seed": req.seed,
                "token_ids": [req.cur_tok],
            })
        pf_tok_count = 0
        for slc in pf_slices:
            req = slc["st"]["req"]
            pf_tok_count += len(slc["tokens"])
            mixed_items.append({
                "slot": slc["slot"],
                "mode": slc["mode"],
                "temperature": req.temperature,
                "top_p": req.top_p,
                "seed": req.seed,
                "token_ids": slc["tokens"],
            })

        try:
            with self.worker.lock:
                _inv = getattr(self.worker, "invalidate_batch_slot_cache", None)
                if callable(_inv):
                    for it in mixed_items:
                        _inv(int(it["slot"]))
                step_ms, step_res = self.worker._step_mixed_unlocked(mixed_items)
        except Exception as e:
            with self._cond:
                for slot, req in decode_reqs:
                    self._active.pop(slot, None)
                    self._slot_cache[slot] = []
                    req.out_q.put(("ERR", str(e)))
                for slc in pf_slices:
                    slot = slc["slot"]
                    self._prefilling.pop(slot, None)
                    self._slot_cache[slot] = []
                    slc["st"]["req"].out_q.put(("ERR", str(e)))
            return

        res_by_slot = {int(r["slot"]): r for r in step_res}
        now = time.monotonic()
        with self._cond:
            self.stats["total_step_mixed_calls"] += 1
            self.stats["total_mixed_prefill_tokens"] += pf_tok_count
            if decode_reqs:
                self.stats["total_step_batches"] += 1
                self.stats["total_active_slot_steps"] += len(decode_reqs)

            for slot, req in decode_reqs:
                r = res_by_slot[slot]
                self._slot_cache[slot].append(req.cur_tok)
                self._lru_tick += 1
                self._slot_last_used[slot] = self._lru_tick

                nt = int(r["next_token_id"])
                req.cur_tok = nt
                req.cur_pos = int(r.get("pos", req.cur_pos + 1))
                req.emitted_count += 1
                lps_m = [float(r["logprob"])] if "logprob" in r else []
                pls_m = [float(r["p_loop"])] if "p_loop" in r else []
                las_m = [int(r["loop_action"])] if "loop_action" in r else []
                req.out_q.put(("TOK", [nt], lps_m, pls_m, las_m))

                if req.cur_pos + 256 >= self.worker.max_context and req.cur_pos + 256 < self.worker.hard_max_context:
                    self.worker.maybe_expand_max_context(req.cur_pos + 4096, reason="cb_decode")

                if nt == req.eos_id:
                    dec_ms = (now - req.t_dec0) * 1000.0
                    req.out_q.put(("DONE", "stop", req.emitted_count, dec_ms, 0))
                    self._active.pop(slot, None)
                elif req.emitted_count >= req.max_tokens or req.cur_pos + 2 >= self.worker.max_context:
                    dec_ms = (now - req.t_dec0) * 1000.0
                    req.out_q.put(("DONE", "length", req.emitted_count, dec_ms, 0))
                    self._active.pop(slot, None)
                elif req.cancelled:
                    self._active.pop(slot, None)

            for slc in pf_slices:
                slot = slc["slot"]
                st = slc["st"]
                req = st["req"]
                r = res_by_slot[slot]
                toks = slc["tokens"]
                if slc["base_append"]:
                    self._slot_cache[slot].extend(toks)
                else:
                    self._slot_cache[slot] = list(toks)
                self._lru_tick += 1
                self._slot_last_used[slot] = self._lru_tick
                st["offset"] = slc["offset"] + len(toks)
                st["pf_ms_acc"] += step_ms

                if slc["is_last"]:
                    self._prefilling.pop(slot, None)
                    cached_tok = int(st["cached_tok"])
                    if cached_tok > 0:
                        self.stats["total_prefix_cache_hits"] += 1
                        self.stats["total_cached_prompt_tokens"] += cached_tok
                    ft = int(r["next_token_id"])
                    req.slot = slot
                    req.cur_tok = ft
                    req.cur_pos = int(r["pos"])
                    req.emitted_count = 1
                    req.t_dec0 = now

                    if req.cur_pos + 256 >= self.worker.max_context and req.cur_pos + 256 < self.worker.hard_max_context:
                        self.worker.maybe_expand_max_context(req.cur_pos + 4096, reason="cb_prefill_done")
                    lps_p = [float(r["logprob"])] if "logprob" in r else []
                    pls_p = [float(r["p_loop"])] if "p_loop" in r else []
                    las_p = [int(r["loop_action"])] if "loop_action" in r else []
                    req.out_q.put(("PREFILL", len(req.prompt_ids), cached_tok, float(st["pf_ms_acc"])))
                    req.out_q.put(("TOK", [ft], lps_p, pls_p, las_p))
                    if ft == req.eos_id:
                        req.out_q.put(("DONE", "stop", 1, 0.0, 0))
                    elif req.max_tokens <= 1 or req.cur_pos + 2 >= self.worker.max_context:
                        req.out_q.put(("DONE", "length", 1, 0.0, 0))
                    elif not req.cancelled:
                        self._active[slot] = req

            if len(self._active) > self.stats["max_concurrent_active_slots"]:
                self.stats["max_concurrent_active_slots"] = len(self._active)

    def _execute_admit(self, admit_plan: List[Tuple[_CBRequest, int, bool, List[int], int]]) -> None:
        # Validate context lengths before calling worker
        valid_plan: List[Tuple[_CBRequest, int, bool, List[int], int]] = []
        for req, slot, append, delta, cached_tok in admit_plan:
            need_c = len(req.prompt_ids) + 4096
            if need_c >= self.worker.max_context:
                try:
                    self.worker.maybe_expand_max_context(need_c, reason="cb_admit")
                except Exception as ex_c:
                    req.out_q.put(("ERR", str(ex_c)))
                    continue
            valid_plan.append((req, slot, append, delta, cached_tok))
        if not valid_plan:
            return

        can_prefill_fork = hasattr(self.worker, "_prefill_fork_unlocked")
        can_fork = hasattr(self.worker, "_fork_slot_unlocked")
        has_multi = hasattr(self.worker, "_prefill_multi_unlocked")

        # B2: Group cold (!append) requests for identical-prompt PREFILL_FORK and partial shared-prefix (>=256) FORK_SLOT!
        cold_indices = [i for i, it in enumerate(valid_plan) if not it[2]]
        warm_indices = [i for i, it in enumerate(valid_plan) if it[2]]

        exact_fork_groups: List[List[int]] = []   # handled directly via PREFILL_FORK (0 extra sweep!)
        phase1_cold_items: List[Dict[str, Any]] = []
        phase1_capture_slots: set = set()
        fork_ops: List[Tuple[int, List[int]]] = []
        phase2_append_items: List[Dict[str, Any]] = []
        fork_ops_count = 0
        fork_saved_tokens = 0
        used_dedup = False

        if (can_prefill_fork or can_fork) and len(cold_indices) >= 2:
            # Step 1: Exact identical cold prompts
            by_prompt: Dict[Tuple[int, ...], List[int]] = {}
            for idx in cold_indices:
                by_prompt.setdefault(tuple(valid_plan[idx][0].prompt_ids), []).append(idx)

            distinct_cold: List[int] = []
            for _key, grp in by_prompt.items():
                p_len = len(valid_plan[grp[0]][0].prompt_ids)
                if len(grp) >= 2 and p_len >= 16 and can_prefill_fork:
                    exact_fork_groups.append(grp)
                    fork_ops_count += len(grp) - 1
                    fork_saved_tokens += (len(grp) - 1) * p_len
                    used_dedup = True
                elif len(grp) >= 2 and p_len >= 2 and can_fork:
                    lead_req, lead_slot, _ap, _d, _ct = valid_plan[grp[0]]
                    sib_slots = [valid_plan[i][1] for i in grp[1:]]
                    phase1_cold_items.append({
                        "slot": lead_slot,
                        "append": False,
                        "temperature": lead_req.temperature,
                        "top_p": lead_req.top_p,
                        "seed": lead_req.seed,
                        "token_ids": lead_req.prompt_ids[:-1],
                    })
                    fork_ops.append((lead_slot, sib_slots))
                    fork_ops_count += len(grp) - 1
                    fork_saved_tokens += (len(grp) - 1) * (p_len - 1)
                    used_dedup = True
                    for i in grp:
                        r_i, sl_i, _a, _dl, _c = valid_plan[i]
                        phase2_append_items.append({
                            "slot": sl_i,
                            "append": True,
                            "temperature": r_i.temperature,
                            "top_p": r_i.top_p,
                            "seed": r_i.seed,
                            "token_ids": [r_i.prompt_ids[-1]],
                        })
                else:
                    distinct_cold.extend(grp)

            # Step 2: Partial shared Turn-0 prefixes (>= shared_prefix_min) across distinct cold prompts
            rem_cold = list(distinct_cold)
            if can_fork and len(rem_cold) >= 2:
                while len(rem_cold) >= 2:
                    best_lcp = 0
                    best_a = -1
                    best_b = -1
                    for ai in range(len(rem_cold)):
                        pa = valid_plan[rem_cold[ai]][0].prompt_ids
                        for bi in range(ai + 1, len(rem_cold)):
                            pb = valid_plan[rem_cold[bi]][0].prompt_ids
                            lim = min(len(pa), len(pb)) - 1
                            if lim < self.shared_prefix_min or lim <= best_lcp:
                                continue
                            lcp = 0
                            while lcp < lim and pa[lcp] == pb[lcp]:
                                lcp += 1
                            if lcp >= self.shared_prefix_min and lcp > best_lcp:
                                best_lcp = lcp
                                best_a = rem_cold[ai]
                                best_b = rem_cold[bi]
                    if best_a < 0:
                        break
                    pref = valid_plan[best_a][0].prompt_ids[:best_lcp]
                    cluster = [best_a, best_b]
                    for idx in rem_cold:
                        if idx == best_a or idx == best_b:
                            continue
                        pi = valid_plan[idx][0].prompt_ids
                        if len(pi) > best_lcp and pi[:best_lcp] == pref:
                            cluster.append(idx)
                    cset = set(cluster)
                    rem_cold = [idx for idx in rem_cold if idx not in cset]
                    lead_req, lead_slot, _ap, _d, _ct = valid_plan[cluster[0]]
                    sib_slots = [valid_plan[i][1] for i in cluster[1:]]
                    phase1_cold_items.append({
                        "slot": lead_slot,
                        "append": False,
                        "temperature": lead_req.temperature,
                        "top_p": lead_req.top_p,
                        "seed": lead_req.seed,
                        "token_ids": pref,
                    })
                    fork_ops.append((lead_slot, sib_slots))
                    fork_ops_count += len(cluster) - 1
                    fork_saved_tokens += (len(cluster) - 1) * best_lcp
                    used_dedup = True
                    for i in cluster:
                        r_i, sl_i, _a, _dl, _c = valid_plan[i]
                        phase2_append_items.append({
                            "slot": sl_i,
                            "append": True,
                            "temperature": r_i.temperature,
                            "top_p": r_i.top_p,
                            "seed": r_i.seed,
                            "token_ids": r_i.prompt_ids[best_lcp:],
                        })

            for idx in rem_cold:
                req, slot, append, delta, _ct = valid_plan[idx]
                phase1_cold_items.append({
                    "slot": slot,
                    "append": False,
                    "temperature": req.temperature,
                    "top_p": req.top_p,
                    "seed": req.seed,
                    "token_ids": delta,
                })
                phase1_capture_slots.add(slot)
            for idx in warm_indices:
                req, slot, append, delta, _ct = valid_plan[idx]
                phase2_append_items.append({
                    "slot": slot,
                    "append": True,
                    "temperature": req.temperature,
                    "top_p": req.top_p,
                    "seed": req.seed,
                    "token_ids": delta,
                })

        res_by_slot: Dict[int, Dict[str, Any]] = {}
        pf_ms = 0.0
        multi_calls = 0
        multi_reqs = 0
        single_calls = 0
        prefill_fork_calls = 0

        try:
            with self.worker.lock:
                _inv = getattr(self.worker, "invalidate_batch_slot_cache", None)
                if callable(_inv):
                    for _req, slot, _ap, _d, _ct in valid_plan:
                        _inv(slot)

                if used_dedup:
                    def _run_pf_list(items_list: List[Dict[str, Any]], capture_slots: Optional[set]) -> None:
                        nonlocal pf_ms, multi_calls, multi_reqs, single_calls
                        if not items_list:
                            return
                        if len(items_list) > 1 and has_multi:
                            ms_p, rs_p = self.worker._prefill_multi_unlocked(items_list)
                            pf_ms += ms_p
                            multi_calls += 1
                            multi_reqs += len(items_list)
                            for r_p in rs_p:
                                sl_p = int(r_p["slot"])
                                if capture_slots is None or sl_p in capture_slots:
                                    res_by_slot[sl_p] = r_p
                        else:
                            for it in items_list:
                                r_p = self.worker._prefill_slot_unlocked(
                                    int(it["slot"]), it["token_ids"], append=bool(it["append"]),
                                    temperature=float(it["temperature"]), top_p=float(it["top_p"]),
                                    seed=int(it["seed"]),
                                )
                                pf_ms += float(r_p["prefill_ms"])
                                single_calls += 1
                                sl_p = int(r_p["slot"])
                                if capture_slots is None or sl_p in capture_slots:
                                    res_by_slot[sl_p] = r_p

                    # Exact identical cold groups via 1-sweep PREFILL_FORK (prefill + broadcast-sample + FORK_SLOT)
                    for grp in exact_fork_groups:
                        lead_req, lead_slot, _ap, _d, _ct = valid_plan[grp[0]]
                        targets = [
                            {
                                "slot": valid_plan[i][1],
                                "temperature": valid_plan[i][0].temperature,
                                "top_p": valid_plan[i][0].top_p,
                                "seed": valid_plan[i][0].seed,
                            }
                            for i in grp
                        ]
                        ms_pf, _ms_fk, rs_pf = self.worker._prefill_fork_unlocked(
                            lead_slot, lead_req.prompt_ids, targets,
                        )
                        pf_ms += ms_pf
                        prefill_fork_calls += 1
                        for r_p in rs_pf:
                            res_by_slot[int(r_p["slot"])] = r_p

                    # Remaining cold / shared prefixes -> FORK_SLOT -> warm & suffix appends
                    _run_pf_list(phase1_cold_items, phase1_capture_slots)
                    for lead_s, sib_slots in fork_ops:
                        self.worker._fork_slot_unlocked(lead_s, sib_slots)
                    _run_pf_list(phase2_append_items, None)
                elif len(valid_plan) > 1 and has_multi:
                    items = [
                        {
                            "slot": slot,
                            "append": append,
                            "temperature": req.temperature,
                            "top_p": req.top_p,
                            "seed": req.seed,
                            "token_ids": delta,
                        }
                        for req, slot, append, delta, _ct in valid_plan
                    ]
                    pf_ms, results = self.worker._prefill_multi_unlocked(items)
                    multi_calls = 1
                    multi_reqs = len(valid_plan)
                    for r in results:
                        res_by_slot[int(r["slot"])] = r
                else:
                    for req, slot, append, delta, _ct in valid_plan:
                        r = self.worker._prefill_slot_unlocked(
                            slot, delta, append=append,
                            temperature=req.temperature, top_p=req.top_p, seed=req.seed,
                        )
                        pf_ms += r["prefill_ms"]
                        single_calls += 1
                        res_by_slot[int(r["slot"])] = r
        except Exception as e:
            with self._cond:
                for _req, slot, _ap, _d, _ct in valid_plan:
                    self._slot_cache[slot] = []
            for req, _slot, _ap, _d, _ct in valid_plan:
                req.out_q.put(("ERR", str(e)))
            return

        now = time.monotonic()
        with self._cond:
            self.stats["total_prefill_multi_calls"] += multi_calls
            self.stats["total_prefill_multi_batched_reqs"] += multi_reqs
            self.stats["total_prefill_single_calls"] += single_calls
            self.stats["total_prefill_fork_calls"] += prefill_fork_calls
            self.stats["total_fork_slot_ops"] += fork_ops_count
            self.stats["total_fork_saved_tokens"] += fork_saved_tokens
            for req, slot, append, delta, cached_tok in valid_plan:
                r = res_by_slot[slot]
                if cached_tok > 0:
                    self.stats["total_prefix_cache_hits"] += 1
                    self.stats["total_cached_prompt_tokens"] += cached_tok
                # Keep mirrored slot_cache strictly aligned with slot_pos[slot] (first_tok NOT stepped yet!)
                if append:
                    self._slot_cache[slot].extend(delta)
                else:
                    self._slot_cache[slot] = list(req.prompt_ids)
                self._lru_tick += 1
                self._slot_last_used[slot] = self._lru_tick

                ft = int(r["first_token_id"])
                req.slot = slot
                req.cur_tok = ft
                req.cur_pos = int(r["pos"])
                req.emitted_count = 1
                req.t_dec0 = now

                lps_a = [float(r["logprob"])] if "logprob" in r else []
                pls_a = [float(r["p_loop"])] if "p_loop" in r else []
                las_a = [int(r["loop_action"])] if "loop_action" in r else []
                req.out_q.put(("PREFILL", len(req.prompt_ids), cached_tok, float(r.get("prefill_ms", pf_ms))))
                req.out_q.put(("TOK", [ft], lps_a, pls_a, las_a))
                if ft == req.eos_id:
                    req.out_q.put(("DONE", "stop", 1, 0.0, 0))
                elif req.max_tokens <= 1 or req.cur_pos + 2 >= self.worker.max_context:
                    req.out_q.put(("DONE", "length", 1, 0.0, 0))
                elif not req.cancelled:
                    self._active[slot] = req

            if len(self._active) > self.stats["max_concurrent_active_slots"]:
                self.stats["max_concurrent_active_slots"] = len(self._active)

    def _execute_step(self, step_batch_reqs: List[Tuple[int, _CBRequest]]) -> None:
        eos_ids = {req.eos_id for _slot, req in step_batch_reqs}
        use_spec = (
            self.batch_suffix_draft
            and len(eos_ids) == 1
            and not any(req.disable_spec for _sl, req in step_batch_reqs)
            and hasattr(self.worker, "_step_batch_spec_unlocked")
        )
        if use_spec:
            eos_id = next(iter(eos_ids))
            spec_items = [
                {
                    "slot": slot,
                    "token_id": req.cur_tok,
                    "temperature": req.temperature,
                    "top_p": req.top_p,
                    "seed": req.seed,
                    "max_emit": max(1, min(req.max_tokens - req.emitted_count, self.worker.max_context - req.cur_pos - 2)),
                }
                for slot, req in step_batch_reqs
            ]
            try:
                with self.worker.lock:
                    spec_res = self.worker._step_batch_spec_unlocked(spec_items, eos_id=eos_id)
            except Exception as e:
                with self._cond:
                    for slot, req in step_batch_reqs:
                        self._active.pop(slot, None)
                        self._slot_cache[slot] = []
                        req.out_q.put(("ERR", str(e)))
                return

            res_by_slot = {int(r["slot"]): r for r in spec_res}
            now = time.monotonic()
            with self._cond:
                self.stats["total_step_batches"] += 1
                self.stats["total_active_slot_steps"] += len(step_batch_reqs)
                self.stats["total_spec_steps"] += 1
                if len(step_batch_reqs) > self.stats["max_concurrent_active_slots"]:
                    self.stats["max_concurrent_active_slots"] = len(step_batch_reqs)
                for slot, req in step_batch_reqs:
                    r = res_by_slot[slot]
                    toks = [int(t) for t in r["token_ids"]]
                    if not toks:
                        continue
                    # Exact KV commit invariant: [req.cur_tok] + toks[:-1] physically stepped; toks[-1] is next input!
                    self._slot_cache[slot].append(req.cur_tok)
                    if len(toks) > 1:
                        self._slot_cache[slot].extend(toks[:-1])
                    self._lru_tick += 1
                    self._slot_last_used[slot] = self._lru_tick

                    req.cur_tok = toks[-1]
                    req.cur_pos += len(toks)
                    req.emitted_count += len(toks)
                    self.stats["total_spec_tokens_emitted"] += len(toks)
                    lps_s = [float(x) for x in (r.get("logprobs") or [])]
                    pls_s = [float(x) for x in (r.get("p_loops") or [])]
                    las_s = [int(x) for x in (r.get("loop_actions") or [])]
                    req.out_q.put(("TOK", toks, lps_s, pls_s, las_s))

                    if req.cur_pos + 256 >= self.worker.max_context and req.cur_pos + 256 < self.worker.hard_max_context:
                        self.worker.maybe_expand_max_context(req.cur_pos + 4096, reason="cb_decode_spec")

                    if toks[-1] == req.eos_id:
                        dec_ms = (now - req.t_dec0) * 1000.0
                        req.out_q.put(("DONE", "stop", req.emitted_count, dec_ms, 0))
                        self._active.pop(slot, None)
                    elif req.emitted_count >= req.max_tokens or req.cur_pos + 2 >= self.worker.max_context:
                        dec_ms = (now - req.t_dec0) * 1000.0
                        req.out_q.put(("DONE", "length", req.emitted_count, dec_ms, 0))
                        self._active.pop(slot, None)
                    elif req.cancelled:
                        self._active.pop(slot, None)
            return

        step_items = [
            {
                "slot": slot,
                "token_id": req.cur_tok,
                "temperature": req.temperature,
                "top_p": req.top_p,
                "seed": req.seed,
            }
            for slot, req in step_batch_reqs
        ]
        try:
            with self.worker.lock:
                step_res = self.worker._step_batch_unlocked(step_items)
        except Exception as e:
            with self._cond:
                for slot, req in step_batch_reqs:
                    self._active.pop(slot, None)
                    self._slot_cache[slot] = []
                    req.out_q.put(("ERR", str(e)))
            return

        res_by_slot = {int(r["slot"]): r for r in step_res}
        now = time.monotonic()
        with self._cond:
            self.stats["total_step_batches"] += 1
            self.stats["total_active_slot_steps"] += len(step_batch_reqs)
            if len(step_batch_reqs) > self.stats["max_concurrent_active_slots"]:
                self.stats["max_concurrent_active_slots"] = len(step_batch_reqs)
            for slot, req in step_batch_reqs:
                r = res_by_slot[slot]
                # Record the EXACT token physically stepped into KV + sconv (req.cur_tok, NOT next_token!)
                self._slot_cache[slot].append(req.cur_tok)
                self._lru_tick += 1
                self._slot_last_used[slot] = self._lru_tick

                nt = int(r["next_token_id"])
                req.cur_tok = nt
                req.cur_pos += 1
                req.emitted_count += 1
                lps_b = [float(r["logprob"])] if "logprob" in r else []
                pls_b = [float(r["p_loop"])] if "p_loop" in r else []
                las_b = [int(r["loop_action"])] if "loop_action" in r else []
                req.out_q.put(("TOK", [nt], lps_b, pls_b, las_b))

                if req.cur_pos + 256 >= self.worker.max_context and req.cur_pos + 256 < self.worker.hard_max_context:
                    self.worker.maybe_expand_max_context(req.cur_pos + 4096, reason="cb_decode")

                if nt == req.eos_id:
                    dec_ms = (now - req.t_dec0) * 1000.0
                    req.out_q.put(("DONE", "stop", req.emitted_count, dec_ms, 0))
                    self._active.pop(slot, None)
                elif req.emitted_count >= req.max_tokens or req.cur_pos + 2 >= self.worker.max_context:
                    dec_ms = (now - req.t_dec0) * 1000.0
                    req.out_q.put(("DONE", "length", req.emitted_count, dec_ms, 0))
                    self._active.pop(slot, None)
                elif req.cancelled:
                    self._active.pop(slot, None)


class _DBRequest:
    __slots__ = (
        "bank",
        "priority",
        "seq",
        "prompt_ids",
        "max_tokens",
        "eos_id",
        "temperature",
        "top_p",
        "seed",
        "image_spans",
        "pin_ckpt",
        "out_q",
        "cancelled",
        "submitted_at",
        "admitted_at",
        "phase",
        "prompt_len",
        "cached_n",
        "cache_src",
        "total_emitted",
    )

    def __init__(
        self,
        bank: int,
        priority: int,
        seq: int,
        prompt_ids: List[int],
        max_tokens: int,
        eos_id: int,
        temperature: float,
        top_p: float,
        seed: int,
        image_spans: Optional[List[ImageSpan]] = None,
        pin_ckpt: bool = False,
    ) -> None:
        self.bank = bank
        self.priority = priority
        self.seq = seq
        self.prompt_ids = prompt_ids
        self.max_tokens = max_tokens
        self.eos_id = eos_id
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self.image_spans = image_spans
        self.pin_ckpt = bool(pin_ckpt)
        self.out_q: "queue.Queue[Tuple[Any, ...]]" = queue.Queue()
        self.cancelled = False
        self.submitted_at = time.monotonic()
        self.admitted_at = self.submitted_at
        self.phase = "queued"
        self.prompt_len = len(prompt_ids)
        self.cached_n = 0
        self.cache_src = "none"
        self.total_emitted = 0


class DualBankScheduler:
    """2-Bank cooperative interleaved scheduler for concurrent n=2 (Bank 0 foreground + Bank 1 compaction/side-calls).

    Preserves 100% of single-slot Blackwell features (786K/262K ShadowKV, full MTP-4, Prompt Checkpoints,
    NVMe Bank-0 persistence, repeat-loop recovery, PREFILL_PROG, IMG_EMBEDS) with 0 extra VRAM by interleaving
    fine-grained BANK_OPEN_BIN / BANK_PREFILL / BANK_STEP / BANK_ABORT calls across Bank 0 and Bank 1.
    """

    def __init__(
        self,
        worker: Any,
        full_chunk: int = 8192,
        fg_steps: int = 2,
        bg_steps: int = 1,
        fg_prefill_chunk_busy: int = 2048,
        bg_prefill_chunk: int = 2048,
        bg_prefill_chunk_busy: int = 1024,
        fg_steps_per_bg_pf: int = 4,
    ) -> None:
        self.worker = worker
        self.full_chunk = max(128, int(full_chunk))
        self.fg_steps = max(1, int(fg_steps))
        self.bg_steps = max(1, int(bg_steps))
        self.fg_prefill_chunk_busy = max(128, min(self.full_chunk, int(fg_prefill_chunk_busy)))
        self.bg_prefill_chunk = max(128, min(self.full_chunk, int(bg_prefill_chunk)))
        self.bg_prefill_chunk_busy = max(128, min(self.full_chunk, int(bg_prefill_chunk_busy)))
        self.fg_steps_per_bg_pf = max(1, int(fg_steps_per_bg_pf))

        self._cond = threading.Condition()
        self._pending: List[List[Tuple[int, int, _DBRequest]]] = [[], []]
        self._active: List[Optional[_DBRequest]] = [None, None]
        self._seq = 0
        self._pause_waiters = 0
        self._drain_waiters = 0
        self._exclusive_active = False
        self._in_worker = False
        self._stopped = False

        # Interleave cycle counters (protected by _cond)
        self._dec_fg_run = 0
        self._dec_bg_run = 0
        self._fg_pf_run = 0
        self._fg_dec_vs_bg_pf = 0
        self._last_bank_exec = -1

        self.stats: Dict[str, Any] = {
            "total_requests": 0,
            "total_bank0_requests": 0,
            "total_bank1_requests": 0,
            "total_concurrent_decode_steps": 0,
            "total_concurrent_prefill_slices": 0,
            "total_bank_switches": 0,
            "total_aborts": 0,
            "fg_steps": self.fg_steps,
            "bg_steps": self.bg_steps,
        }

        self._thread = threading.Thread(target=self._run_loop, name="inkd-dual-bank", daemon=True)
        self._thread.start()

    def close(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        self._thread.join(timeout=5.0)

    def choose_bank(
        self,
        req_priority: int,
        conversation_id: str,
        num_tools: int,
        prompt_len: int,
        has_images: bool = False,
    ) -> int:
        scratch_cap = int(getattr(self.worker, "scratch_context", 0))
        if has_images or scratch_cap <= 0 or prompt_len + 2048 > scratch_cap:
            return 0
        cid = (conversation_id or "").strip().lower()
        if cid.startswith("sleep:") or req_priority > 5:
            return 1
        if cid.startswith("main:") or cid.startswith("job:"):
            return 0
        if req_priority == 0 and (num_tools > 0 or prompt_len >= 32768):
            return 0
        return 1

    @contextmanager
    def exclusive_session(self, drain_active: bool = True) -> Iterator[None]:
        """Coordinate worker maintenance commands with active banks.

        - drain_active=False: pauses right between ~50ms steps without waiting for active banks to finish
          (safe for VRAM evict/reclaim, KV disk save, SHRINK_KV Bank-1 cleanup, draft temp tuning).
        - drain_active=True: pauses new admissions and drains active banks cleanly before destructive ops
          (reload_adapter, set_steer).
        """
        with self._cond:
            if drain_active:
                self._drain_waiters += 1
            else:
                self._pause_waiters += 1
            self._cond.notify_all()
            try:
                while (
                    self._in_worker
                    or self._exclusive_active
                    or (drain_active and (self._active[0] is not None or self._active[1] is not None))
                ):
                    self._cond.wait()
                self._exclusive_active = True
            except BaseException:
                if drain_active:
                    self._drain_waiters -= 1
                else:
                    self._pause_waiters -= 1
                self._cond.notify_all()
                raise
        try:
            yield
        finally:
            with self._cond:
                self._exclusive_active = False
                if drain_active:
                    self._drain_waiters -= 1
                else:
                    self._pause_waiters -= 1
                self._cond.notify_all()

    def try_shrink_bank1(self) -> Optional[Dict[str, Any]]:
        """Clear Bank-1 scratch on /v1/conversations/end if Bank 1 is idle, without interrupting Bank 0."""
        with self._cond:
            if self._active[1] is not None or len(self._pending[1]) > 0:
                return None
        with self.exclusive_session(drain_active=False):
            with self._cond:
                if self._active[1] is not None:
                    return None
            with self.worker.lock:
                return self.worker._shrink_kv_unlocked()

    def snapshot_stats(self) -> Dict[str, Any]:
        with self._cond:
            out = dict(self.stats)
            a0 = self._active[0]
            a1 = self._active[1]
            n_run = (1 if a0 is not None else 0) + (1 if a1 is not None else 0)
            p0 = len(self._pending[0])
            p1 = len(self._pending[1])
            t0 = (a0.prompt_len + a0.total_emitted) if a0 is not None else 0
            t1 = (a1.prompt_len + a1.total_emitted) if a1 is not None else 0
            out["active_banks"] = n_run
            out["active_bank0"] = a0 is not None
            out["active_bank1"] = a1 is not None
            out["bank0_phase"] = a0.phase if a0 is not None else "idle"
            out["bank1_phase"] = a1.phase if a1 is not None else "idle"
            out["pending_bank0"] = p0
            out["pending_bank1"] = p1
            out["pending_requests"] = p0 + p1
            out["in_use_tokens"] = t0 + t1
            out["max_seq_tokens"] = max(t0, t1)
            return out

    def submit_stream(
        self,
        bank: int,
        priority: int,
        prompt_ids: List[int],
        max_tokens: int,
        eos_id: int,
        temperature: float,
        top_p: float,
        seed: int,
        image_spans: Optional[List[ImageSpan]] = None,
        pin_ckpt: bool = False,
        emit_queued_cb: Any = None,
        timing_info: Optional[Dict[str, float]] = None,
        stochastic_halt: bool = False,
        disable_spec: bool = False,
    ):
        with self._cond:
            self._seq += 1
            req = _DBRequest(
                bank=bank,
                priority=int(priority),
                seq=self._seq,
                prompt_ids=prompt_ids,
                max_tokens=max_tokens,
                eos_id=eos_id,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                image_spans=image_spans,
                pin_ckpt=pin_ckpt,
            )
            self.stats["total_requests"] += 1
            if bank == 0:
                self.stats["total_bank0_requests"] += 1
            else:
                self.stats["total_bank1_requests"] += 1
            heapq.heappush(self._pending[bank], (req.priority, req.seq, req))
            self._cond.notify_all()

        wait_recorded = False
        try:
            while True:
                if emit_queued_cb is not None and not wait_recorded:
                    try:
                        ev = req.out_q.get(timeout=0.25)
                    except queue.Empty:
                        if req.phase == "queued":
                            if not emit_queued_cb():
                                return
                        continue
                else:
                    ev = req.out_q.get()
                if not wait_recorded:
                    wait_recorded = True
                    if timing_info is not None:
                        timing_info["lock_wait_ms"] = max(0.0, (req.admitted_at - req.submitted_at) * 1000.0)
                yield ev
                if ev[0] in ("DONE", "ERR"):
                    return
        finally:
            with self._cond:
                req.cancelled = True
                # Remove directly if still queued (not yet admitted to worker)
                pq = self._pending[bank]
                for idx, (_pr, _sq, item) in enumerate(pq):
                    if item is req:
                        pq.pop(idx)
                        heapq.heapify(pq)
                        break
                self._cond.notify_all()

    def _pick_action_locked(self) -> Optional[Tuple[Any, ...]]:
        # 1. Immediately abort any cancelled active bank (foreground first)
        for b in (0, 1):
            a = self._active[b]
            if a is not None and a.cancelled:
                return ("ABORT", b, a)

        # 2. Admit queued requests onto idle banks (foreground Bank 0 first)
        if self._pause_waiters == 0 and self._drain_waiters == 0:
            for b in (0, 1):
                if self._active[b] is None and self._pending[b]:
                    while self._pending[b]:
                        _pr, _sq, cand = heapq.heappop(self._pending[b])
                        if not cand.cancelled:
                            return ("OPEN", b, cand)

        # 3. Execute next prefill slice or decode step across active banks
        a0 = self._active[0]
        a1 = self._active[1]
        if a0 is None and a1 is None:
            return None

        if a0 is not None and a1 is None:
            self._dec_fg_run = 0
            self._dec_bg_run = 0
            self._fg_pf_run = 0
            self._fg_dec_vs_bg_pf = 0
            if a0.phase == "prefilling":
                return ("PREFILL", 0, a0, self.full_chunk, False)
            return ("STEP", 0, a0, False)

        if a1 is not None and a0 is None:
            self._dec_fg_run = 0
            self._dec_bg_run = 0
            self._fg_pf_run = 0
            self._fg_dec_vs_bg_pf = 0
            if a1.phase == "prefilling":
                return ("PREFILL", 1, a1, self.bg_prefill_chunk, False)
            return ("STEP", 1, a1, False)

        # Both Bank 0 and Bank 1 are concurrently active!
        assert a0 is not None and a1 is not None
        if a0.phase == "prefilling":
            # Prioritize foreground TTFT (normal delta finishes in 1 slice), but yield periodically
            # during multi-hundred-K cold prefills so Bank 1 never starves for minutes.
            if self._fg_pf_run < 2:
                self._fg_pf_run += 1
                return ("PREFILL", 0, a0, self.fg_prefill_chunk_busy, True)
            self._fg_pf_run = 0
            if a1.phase == "prefilling":
                return ("PREFILL", 1, a1, self.bg_prefill_chunk_busy, True)
            return ("STEP", 1, a1, True)

        self._fg_pf_run = 0
        if a1.phase == "prefilling":
            # Foreground decoding while compaction prefills: stream fg_steps_per_bg_pf MTP steps (~220ms / ~14 tok)
            # per 1 small Bank-1 prefill slice (~350ms).
            if self._fg_dec_vs_bg_pf < self.fg_steps_per_bg_pf:
                self._fg_dec_vs_bg_pf += 1
                return ("STEP", 0, a0, True)
            self._fg_dec_vs_bg_pf = 0
            return ("PREFILL", 1, a1, self.bg_prefill_chunk_busy, True)

        # Both decoding: weighted fg_steps:bg_steps (default 2:1) foreground:compaction interleaving
        self._fg_dec_vs_bg_pf = 0
        if self._dec_fg_run < self.fg_steps:
            self._dec_fg_run += 1
            return ("STEP", 0, a0, True)
        self._dec_bg_run += 1
        if self._dec_bg_run >= self.bg_steps:
            self._dec_fg_run = 0
            self._dec_bg_run = 0
        return ("STEP", 1, a1, True)

    def _run_loop(self) -> None:
        while True:
            action: Optional[Tuple[Any, ...]] = None
            with self._cond:
                while not self._stopped:
                    if self._exclusive_active or self._pause_waiters > 0:
                        self._cond.wait()
                        continue
                    action = self._pick_action_locked()
                    if action is not None:
                        self._in_worker = True
                        break
                    self._cond.wait()
                if self._stopped:
                    return

            assert action is not None
            shrink_b1_if_idle = False
            try:
                kind = action[0]
                bank = int(action[1])
                if self._last_bank_exec >= 0 and self._last_bank_exec != bank:
                    with self._cond:
                        self.stats["total_bank_switches"] += 1
                self._last_bank_exec = bank

                if kind == "ABORT":
                    req: _DBRequest = action[2]
                    try:
                        with self.worker.lock:
                            self.worker._bank_abort_unlocked(bank)
                    except Exception as e:
                        sys.stderr.write(f"[inkd-dual-bank] BANK_ABORT b{bank} error: {e}\n")
                    with self._cond:
                        if self._active[bank] is req:
                            self._active[bank] = None
                        self.stats["total_aborts"] += 1
                        if bank == 1 and self._active[1] is None and len(self._pending[1]) == 0:
                            shrink_b1_if_idle = True

                elif kind == "OPEN":
                    req = action[2]
                    req.admitted_at = time.monotonic()
                    try:
                        with self.worker.lock:
                            info = self.worker._bank_open_unlocked(
                                bank,
                                req.prompt_ids,
                                req.max_tokens,
                                req.eos_id,
                                req.temperature,
                                req.top_p,
                                req.seed,
                                image_spans=req.image_spans,
                                pin_ckpt=req.pin_ckpt,
                            )
                        req.image_spans = None  # release host vision buffers early
                        req.cached_n = int(info["cached_n"])
                        req.cache_src = str(info["cache_src"])
                        req.phase = "prefilling"
                        with self._cond:
                            self._active[bank] = req
                        req.out_q.put((
                            "PREFILL_PROG",
                            req.cached_n,
                            req.prompt_len,
                            req.cached_n,
                            req.cache_src,
                            0.0,
                            -1,
                        ))
                    except Exception as e:
                        req.out_q.put(("ERR", str(e)))

                elif kind == "PREFILL":
                    req = action[2]
                    chunk_sz = int(action[3])
                    is_concurrent = bool(action[4])
                    try:
                        with self.worker.lock:
                            res = self.worker._bank_prefill_unlocked(bank, chunk_sz)
                        if is_concurrent:
                            with self._cond:
                                self.stats["total_concurrent_prefill_slices"] += 1
                        if res[0] == "BPROG":
                            _, _b, done_t, tot_t, cache_t, csrc, tps_v, eta_v = res
                            req.out_q.put(("PREFILL_PROG", done_t, tot_t, cache_t, csrc, tps_v, eta_v))
                        else:
                            _, _b, tot_t, cache_t, pf_ms, first_tok, is_done, fin_reason = res
                            req.total_emitted = 1
                            req.out_q.put((
                                "PREFILL_PROG",
                                tot_t,
                                tot_t,
                                cache_t,
                                req.cache_src,
                                (tot_t - cache_t) / max(pf_ms / 1000.0, 1e-4) if tot_t > cache_t else 0.0,
                                0,
                            ))
                            req.out_q.put(("PREFILL", tot_t, cache_t, pf_ms))
                            req.out_q.put(("TOK", [first_tok]))
                            if is_done:
                                req.out_q.put(("DONE", fin_reason, 1, 0.0, 0))
                                with self._cond:
                                    if self._active[bank] is req:
                                        self._active[bank] = None
                                    if bank == 1 and self._active[1] is None and len(self._pending[1]) == 0:
                                        shrink_b1_if_idle = True
                            else:
                                req.phase = "decoding"
                    except Exception as e:
                        with self._cond:
                            if self._active[bank] is req:
                                self._active[bank] = None
                            if bank == 1 and self._active[1] is None and len(self._pending[1]) == 0:
                                shrink_b1_if_idle = True
                        req.out_q.put(("ERR", str(e)))

                elif kind == "STEP":
                    req = action[2]
                    is_concurrent = bool(action[3])
                    try:
                        with self.worker.lock:
                            res = self.worker._bank_step_unlocked(bank)
                        if is_concurrent:
                            with self._cond:
                                self.stats["total_concurrent_decode_steps"] += 1
                        _, _b, is_done, fin_reason, tot_emitted, dec_ms, mtp_steps, tids = res
                        req.total_emitted = tot_emitted
                        if tids:
                            req.out_q.put(("TOK", tids))
                        if is_done:
                            req.out_q.put(("DONE", fin_reason, tot_emitted, dec_ms, mtp_steps))
                            with self._cond:
                                if self._active[bank] is req:
                                    self._active[bank] = None
                                if bank == 1 and self._active[1] is None and len(self._pending[1]) == 0:
                                    shrink_b1_if_idle = True
                    except Exception as e:
                        with self._cond:
                            if self._active[bank] is req:
                                self._active[bank] = None
                            if bank == 1 and self._active[1] is None and len(self._pending[1]) == 0:
                                shrink_b1_if_idle = True
                        req.out_q.put(("ERR", str(e)))

                if shrink_b1_if_idle:
                    try:
                        with self.worker.lock:
                            self.worker._shrink_kv_unlocked()
                    except Exception as e:
                        sys.stderr.write(f"[inkd-dual-bank] auto Bank-1 SHRINK_KV error: {e}\n")
            finally:
                with self._cond:
                    self._in_worker = False
                    self._cond.notify_all()


_SLOT_KV_HDR_STRUCT = struct.Struct("<8sIIQQiiiiQ8iQ2Q")
assert _SLOT_KV_HDR_STRUCT.size == 112


class Bank1DiskKvStore:
    """Header-indexed on-disk LRU cache of compacted Bank-1 subagent KV snapshots (`INKDSK01`).

    Startup scans only the 112-byte header + `token_ids[0..pos)` of each `.kvbin` file (<5 ms, 0 VRAM),
    pruning files with mismatched model/adapter fingerprints or truncated payloads.
    """

    def __init__(
        self,
        kv_dir: str,
        max_gib: float = 12.0,
        model_fp: int = 0,
        adapter_fp: int = 0,
    ) -> None:
        self.kv_dir = (kv_dir or "").strip()
        self.max_bytes = max(1, int(float(max_gib) * (1024.0 ** 3))) if self.kv_dir else 0
        self.model_fp = int(model_fp)
        self.adapter_fp = int(adapter_fp)
        self._lock = threading.Lock()
        # path -> {"path", "tokens", "pos", "bytes", "mtime", "session_key"}
        self.entries: Dict[str, Dict[str, Any]] = {}
        self.disk_saves = 0
        self.disk_revivals = 0
        self.disk_revived_tokens = 0
        self.disk_stale_pruned = 0

        if self.kv_dir:
            os.makedirs(self.kv_dir, exist_ok=True)
            self.scan_dir(self.model_fp, self.adapter_fp)

    @property
    def enabled(self) -> bool:
        return bool(self.kv_dir)

    def path_for_session(self, session_key: str) -> str:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", session_key)[:96]
        return os.path.join(self.kv_dir, f"{safe}.kvbin")

    @staticmethod
    def _read_header_and_tokens(
        fpath: str,
        expected_model_fp: int,
        expected_adapter_fp: int,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        try:
            st = os.stat(fpath)
        except OSError as e:
            return None, f"stat failed: {e}"
        if st.st_size < _SLOT_KV_HDR_STRUCT.size:
            return None, "truncated header"
        try:
            with open(fpath, "rb") as fp:
                raw_hdr = fp.read(_SLOT_KV_HDR_STRUCT.size)
                if len(raw_hdr) != _SLOT_KV_HDR_STRUCT.size:
                    return None, "short header read"
                vals = _SLOT_KV_HDR_STRUCT.unpack(raw_hdr)
                magic = vals[0]
                version = vals[1]
                mfp = vals[3]
                afp = vals[4]
                pos = vals[5]
                payload_bytes = vals[18]
                if magic != b"INKDSK01" or version != 1:
                    return None, "magic/version mismatch"
                if pos <= 0 or st.st_size != _SLOT_KV_HDR_STRUCT.size + payload_bytes:
                    return None, "size/pos mismatch"
                if expected_model_fp != 0:
                    if mfp != expected_model_fp:
                        return None, "model_fingerprint mismatch"
                    if afp != expected_adapter_fp:
                        return None, "adapter_fingerprint mismatch"
                elif expected_adapter_fp != 0 and afp != expected_adapter_fp:
                    return None, "adapter_fingerprint mismatch"
                tok_bytes = pos * 4
                if tok_bytes > payload_bytes:
                    return None, "token payload overflow"
                raw_toks = fp.read(tok_bytes)
                if len(raw_toks) != tok_bytes:
                    return None, "truncated tokens"
        except OSError as e:
            return None, f"read failed: {e}"
        arr = array.array("i")
        arr.frombytes(raw_toks)
        if sys.byteorder != "little":
            arr.byteswap()
        base = os.path.basename(fpath)
        skey = base[:-6] if base.endswith(".kvbin") else base
        return {
            "path": fpath,
            "tokens": list(arr),
            "pos": int(pos),
            "bytes": int(st.st_size),
            "mtime": float(st.st_mtime),
            "session_key": skey,
        }, None

    def scan_dir(self, expected_model_fp: int, expected_adapter_fp: int) -> None:
        if not self.kv_dir:
            return
        with self._lock:
            self.model_fp = int(expected_model_fp)
            self.adapter_fp = int(expected_adapter_fp)
            self.entries.clear()
            try:
                names = os.listdir(self.kv_dir)
            except OSError:
                return
            for name in names:
                fpath = os.path.join(self.kv_dir, name)
                if ".tmp" in name:
                    try:
                        os.unlink(fpath)
                    except OSError:
                        pass
                    continue
                if not name.endswith(".kvbin"):
                    continue
                entry, err = self._read_header_and_tokens(fpath, self.model_fp, self.adapter_fp)
                if entry is None:
                    try:
                        os.unlink(fpath)
                    except OSError:
                        pass
                    self.disk_stale_pruned += 1
                    sys.stderr.write(f"[inkd-b1-disk] Pruned stale/invalid snapshot {name}: {err}\n")
                else:
                    self.entries[fpath] = entry
            self._enforce_lru_cap_locked()
            if self.entries or self.disk_stale_pruned:
                tot_gib = sum(e["bytes"] for e in self.entries.values()) / float(1 << 30)
                sys.stderr.write(
                    f"[inkd-b1-disk] Indexed {len(self.entries)} valid Bank-1 snapshot(s) "
                    f"({tot_gib:.2f} GiB, pruned={self.disk_stale_pruned}) from {self.kv_dir}\n"
                )

    def _enforce_lru_cap_locked(self, protected_path: str = "") -> None:
        if not self.kv_dir or self.max_bytes <= 0:
            return
        total_b = sum(int(e["bytes"]) for e in self.entries.values())
        if total_b <= self.max_bytes:
            return
        ordered = sorted(self.entries.values(), key=lambda e: (e["mtime"], e["path"]))
        for entry in ordered:
            if total_b <= self.max_bytes:
                break
            p = entry["path"]
            if p == protected_path and len(self.entries) > 1:
                continue
            try:
                os.unlink(p)
            except OSError:
                pass
            self.entries.pop(p, None)
            total_b -= int(entry["bytes"])

    def find_best_prefix(self, prompt_ids: List[int]) -> Optional[Dict[str, Any]]:
        if not self.kv_dir:
            return None
        plen = len(prompt_ids)
        with self._lock:
            best: Optional[Dict[str, Any]] = None
            best_len = 0
            best_mt = -1.0
            for entry in self.entries.values():
                elen = int(entry["pos"])
                if 0 < elen < plen and elen >= best_len:
                    if prompt_ids[:elen] == entry["tokens"]:
                        if elen > best_len or entry["mtime"] > best_mt:
                            best = entry
                            best_len = elen
                            best_mt = float(entry["mtime"])
            return dict(best) if best is not None else None

    def record_saved(self, path: str, tokens: List[int], file_bytes: int, session_key: str) -> None:
        if not self.kv_dir:
            return
        now = time.time()
        try:
            st = os.stat(path)
            file_bytes = int(st.st_size)
            now = float(st.st_mtime)
        except OSError:
            pass
        with self._lock:
            self.entries[path] = {
                "path": path,
                "tokens": list(tokens),
                "pos": len(tokens),
                "bytes": int(file_bytes),
                "mtime": now,
                "session_key": session_key,
            }
            self.disk_saves += 1
            self._enforce_lru_cap_locked(protected_path=path)

    def record_revival(self, path: str, revived_tokens: int) -> None:
        with self._lock:
            self.disk_revivals += 1
            self.disk_revived_tokens += int(revived_tokens)
            if path in self.entries:
                now = time.time()
                self.entries[path]["mtime"] = now
                try:
                    os.utime(path, (now, now))
                except OSError:
                    pass

    def prune_entry(self, path: str, is_stale: bool = True) -> None:
        with self._lock:
            self.entries.pop(path, None)
            try:
                if os.path.exists(path):
                    os.unlink(path)
            except OSError:
                pass
            if is_stale:
                self.disk_stale_pruned += 1

    def snapshot_stats(self) -> Dict[str, Any]:
        with self._lock:
            tot_b = sum(int(e["bytes"]) for e in self.entries.values())
            return {
                "disk_kv_dir": self.kv_dir,
                "disk_kv_files": len(self.entries),
                "disk_kv_gib": round(tot_b / float(1 << 30), 4),
                "disk_saves": self.disk_saves,
                "disk_revivals": self.disk_revivals,
                "disk_revived_tokens": self.disk_revived_tokens,
                "disk_stale_pruned": self.disk_stale_pruned,
            }


class ElasticDualBankScheduler:
    """Elastic Dual-Bank Scheduler: isolated Bank 0 (512K ShadowKV + MTP-4) + Elastic 8-Slot Bank-1 Pool.

    - Zero overhead at 0 active Bank-1 subagents (0 allocated Bank-1 slots, full Bank-0 interactive speed).
    - Dynamic scale-up (0 -> 1 -> ... -> K_max) with power-of-2 per-slot rings sharing `total_context` (512K).
    - True batched Bank-1 execution using Track-B `PREFILL_FORK` + `FORK_SLOT` + `PREFILL_MULTI` +
      `STEP_MIXED` + `STEP_BATCH`, interleaving `fg_steps:bg_steps` (2:1) when Bank 0 is active.
    - Automatic idle scale-down (`K -> 0`) + `PROMOTE_VRAM` expert re-promotion after `idle_reclaim_s`.
    - Optional Bank-1 disk KV persistence (`SAVE_SLOT_KV` / `LOAD_SLOT_KV`) + automatic revival on restart!
    """

    DISK_SAVE_MIN_POS = 512
    DISK_SAVE_DELTA_POS = 4096

    def __init__(
        self,
        worker: Any,
        max_slots: int = 8,
        total_context: int = 524288,
        init_ring: int = 8192,
        idle_reclaim_s: float = 60.0,
        full_chunk: int = 8192,
        fg_steps: int = 2,
        bg_steps: int = 1,
        fg_prefill_chunk_busy: int = 2048,
        fg_steps_per_bg_pf: int = 4,
        coalesce_ms: float = 2.0,
        mixed_budget: int = 512,
        shared_prefix_min: int = 256,
        disk_kv_dir: str = "",
        disk_kv_max_gib: float = 12.0,
    ) -> None:
        self.worker = worker
        self.max_slots = max(1, min(8, int(max_slots)))
        self.total_context = max(1024, int(total_context))
        self.init_ring = self._pow2_ring_raw(max(1024, int(init_ring)))
        self.idle_reclaim_s = max(0.05, float(idle_reclaim_s))
        self.full_chunk = max(128, int(full_chunk))
        self.fg_steps = max(1, int(fg_steps))
        self.bg_steps = max(1, int(bg_steps))
        self.fg_prefill_chunk_busy = max(128, min(self.full_chunk, int(fg_prefill_chunk_busy)))
        self.fg_steps_per_bg_pf = max(1, int(fg_steps_per_bg_pf))
        self.coalesce_s = max(0.0, float(coalesce_ms) / 1000.0)
        self.mixed_budget = max(0, int(mixed_budget))
        self.shared_prefix_min = max(16, int(shared_prefix_min))

        self.disk_store: Optional[Bank1DiskKvStore] = (
            Bank1DiskKvStore(
                kv_dir=disk_kv_dir,
                max_gib=disk_kv_max_gib,
                model_fp=int(getattr(worker, "model_fingerprint", 0)),
                adapter_fp=int(getattr(worker, "adapter_fingerprint", 0)),
            )
            if (disk_kv_dir or "").strip()
            else None
        )

        self._cond = threading.Condition()
        # Bank 0 state (single-slot ShadowKV + MTP-4)
        self._b0_pending: List[Tuple[int, int, _DBRequest]] = []
        self._b0_active: Optional[_DBRequest] = None

        # Bank 1 elastic multi-slot pool state
        self._b1_pending: List[Tuple[int, int, _CBRequest]] = []
        self._b1_active: Dict[int, _CBRequest] = {}
        self._b1_prefilling: Dict[int, Dict[str, Any]] = {}
        self._b1_allocated: List[bool] = [False for _ in range(self.max_slots)]
        self._b1_ring: List[int] = [0 for _ in range(self.max_slots)]
        self._b1_cache: List[List[int]] = [[] for _ in range(self.max_slots)]
        self._b1_dirty: List[bool] = [False for _ in range(self.max_slots)]
        self._b1_last_saved_pos: List[int] = [0 for _ in range(self.max_slots)]
        self._b1_session_key: List[str] = ["" for _ in range(self.max_slots)]
        self._b1_last_used: List[int] = [0 for _ in range(self.max_slots)]
        self._b1_halt_mode: List[int] = [-1 for _ in range(self.max_slots)]
        self._b1_ephemeral: List[bool] = [False for _ in range(self.max_slots)]
        self._b1_idle_since: Optional[float] = None
        self._lru_tick = 0
        self._session_seq = 0

        self._seq = 0
        self._pause_waiters = 0
        self._drain_waiters = 0
        self._exclusive_active = False
        self._in_worker = False
        self._stopped = False

        # Interleave counters
        self._dec_fg_run = 0
        self._dec_bg_run = 0
        self._fg_pf_run = 0
        self._fg_dec_vs_bg_pf = 0
        self._last_bank_exec = -1

        self.stats: Dict[str, Any] = {
            "total_requests": 0,
            "total_bank0_requests": 0,
            "total_bank1_requests": 0,
            "total_concurrent_decode_steps": 0,
            "total_concurrent_prefill_slices": 0,
            "total_bank_switches": 0,
            "total_aborts": 0,
            "fg_steps": self.fg_steps,
            "bg_steps": self.bg_steps,
            # Elastic Bank-1 counters
            "scale_ups": 0,
            "scale_downs": 0,
            "vram_evicted_bytes": 0,
            "vram_promoted_bytes": 0,
            "prefill_fork_calls": 0,
            "fork_slot_ops": 0,
            "fork_saved_tokens": 0,
            "prefill_multi_calls": 0,
            "step_mixed_calls": 0,
            "step_batch_calls": 0,
            "spec_steps": 0,
            "spec_tokens_emitted": 0,
            "prefix_cache_hits": 0,
            "cached_prompt_tokens": 0,
            "max_concurrent_bank1_slots": 0,
            "rl_bank1_requests": 0,
        }

        self._thread = threading.Thread(target=self._run_loop, name="inkd-elastic-bank1", daemon=True)
        self._thread.start()

    @staticmethod
    def _pow2_ring_raw(v: int) -> int:
        r = 1024
        while r < v:
            r <<= 1
        return r

    def _pow2_ring(self, need: int) -> int:
        r = self.init_ring
        while r < need and r < self.total_context:
            r <<= 1
        return min(self.total_context, ((r + 63) // 64) * 64)

    def _b1_alloc_count_locked(self) -> int:
        return sum(1 for a in self._b1_allocated if a)

    def _b1_total_ring_locked(self) -> int:
        return sum(self._b1_ring[s] for s in range(self.max_slots) if self._b1_allocated[s])

    def _new_session_key_locked(self, prompt_ids: List[int]) -> str:
        self._session_seq += 1
        head = ",".join(map(str, prompt_ids[:128])).encode("utf-8")
        h = hashlib.sha256(head).hexdigest()[:12]
        return f"b1_{h}_{self._session_seq}"

    def flush_all_bank1_to_disk(self) -> int:
        """Atomically persist all allocated Bank-1 slots with pos >= 512 to disk_kv_dir (graceful shutdown)."""
        if self.disk_store is None or not self.disk_store.enabled:
            return 0
        saved_cnt = 0
        with self.worker.lock:
            for s in range(self.max_slots):
                with self._cond:
                    if not self._b1_allocated[s]:
                        continue
                    toks = list(self._b1_cache[s])
                    skey = self._b1_session_key[s] or self._new_session_key_locked(toks)
                    self._b1_session_key[s] = skey
                if len(toks) < self.DISK_SAVE_MIN_POS:
                    continue
                if self._save_b1_slot_worker_locked(s, toks, skey):
                    saved_cnt += 1
        return saved_cnt

    def close(self) -> None:
        # Flush all live Bank-1 slots with pos >= 512 before terminating the worker so restarts revive them!
        try:
            with self.exclusive_session(drain_active=False):
                self.flush_all_bank1_to_disk()
        except Exception as e:
            sys.stderr.write(f"[inkd-elastic] Shutdown Bank-1 disk flush error: {e}\n")
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        self._thread.join(timeout=5.0)

    def on_adapter_reloaded(self) -> None:
        with self._cond:
            for s in range(self.max_slots):
                self._b1_allocated[s] = False
                self._b1_ring[s] = 0
                self._b1_cache[s] = []
                self._b1_dirty[s] = False
                self._b1_last_saved_pos[s] = 0
                self._b1_session_key[s] = ""
                self._b1_last_used[s] = 0
                self._b1_halt_mode[s] = -1
                self._b1_ephemeral[s] = False
            self._b1_idle_since = None
        if self.disk_store is not None:
            self.disk_store.scan_dir(
                int(getattr(self.worker, "model_fingerprint", 0)),
                int(getattr(self.worker, "adapter_fingerprint", 0)),
            )

    def choose_bank(
        self,
        req_priority: int,
        conversation_id: str,
        num_tools: int,
        prompt_len: int,
        has_images: bool = False,
    ) -> int:
        if has_images or prompt_len + 2048 > self.total_context:
            return 0
        cid = (conversation_id or "").strip().lower()
        if cid.startswith(("sleep:", "subagent:", "worker:", "bg:")) or req_priority > 5:
            return 1
        if cid.startswith(("main:", "job:")):
            return 0
        if req_priority == 0 and (num_tools > 0 or prompt_len >= 32768):
            return 0
        return 1

    @contextmanager
    def exclusive_session(self, drain_active: bool = True) -> Iterator[None]:
        with self._cond:
            if drain_active:
                self._drain_waiters += 1
            else:
                self._pause_waiters += 1
            self._cond.notify_all()
            try:
                while (
                    self._in_worker
                    or self._exclusive_active
                    or (
                        drain_active
                        and (
                            self._b0_active is not None
                            or bool(self._b1_active)
                            or bool(self._b1_prefilling)
                        )
                    )
                ):
                    self._cond.wait()
                self._exclusive_active = True
            except BaseException:
                if drain_active:
                    self._drain_waiters -= 1
                else:
                    self._pause_waiters -= 1
                self._cond.notify_all()
                raise
        try:
            yield
        finally:
            with self._cond:
                self._exclusive_active = False
                if drain_active:
                    self._drain_waiters -= 1
                else:
                    self._pause_waiters -= 1
                self._cond.notify_all()

    def try_shrink_bank1(self) -> Optional[Dict[str, Any]]:
        """Defer Bank-1 reclaim on /v1/conversations/end to the idle timer so active subagent waves do not thrash VRAM."""
        with self._cond:
            alloc = self._b1_alloc_count_locked()
        return {
            "shrunk": False,
            "global_ring": self.worker.max_context,
            "vram_experts": 0,
            "allocated_bank1_slots": alloc,
            "deferred_to_idle_reclaim_s": self.idle_reclaim_s,
        }

    def force_reclaim_bank1(self) -> Optional[Dict[str, Any]]:
        """Explicitly flush and reclaim all idle Bank-1 slots immediately (for /internal/elastic/reclaim)."""
        with self._cond:
            if self._b1_active or self._b1_prefilling or self._b1_pending:
                return None
            if self._b1_alloc_count_locked() == 0:
                return {"shrunk": False, "global_ring": self.worker.max_context, "vram_experts": 0}
        with self.exclusive_session(drain_active=False):
            with self._cond:
                if self._b1_active or self._b1_prefilling:
                    return None
            return self._do_idle_reclaim_all()

    def snapshot_elastic_stats(self) -> Dict[str, Any]:
        with self._cond:
            alloc_slots = self._b1_alloc_count_locked()
            tot_ring = self._b1_total_ring_locked()
            out: Dict[str, Any] = {
                "enabled": True,
                "max_slots": self.max_slots,
                "allocated_slots": alloc_slots,
                "active_slots": len(self._b1_active),
                "prefilling_slots": len(self._b1_prefilling),
                "pending_requests": len(self._b1_pending),
                "total_ring_tokens": tot_ring,
                "max_total_context": self.total_context,
                "init_ring": self.init_ring,
                "idle_reclaim_s": self.idle_reclaim_s,
                "slot_rings": list(self._b1_ring),
                "scale_ups": int(self.stats["scale_ups"]),
                "scale_downs": int(self.stats["scale_downs"]),
                "vram_evicted_gib": round(self.stats["vram_evicted_bytes"] / float(1 << 30), 4),
                "vram_promoted_gib": round(self.stats["vram_promoted_bytes"] / float(1 << 30), 4),
                "prefill_fork_calls": int(self.stats["prefill_fork_calls"]),
                "fork_slot_ops": int(self.stats["fork_slot_ops"]),
                "fork_saved_tokens": int(self.stats["fork_saved_tokens"]),
                "prefill_multi_calls": int(self.stats["prefill_multi_calls"]),
                "step_mixed_calls": int(self.stats["step_mixed_calls"]),
                "step_batch_calls": int(self.stats["step_batch_calls"]),
                "spec_steps": int(self.stats["spec_steps"]),
                "spec_tokens_emitted": int(self.stats["spec_tokens_emitted"]),
                "prefix_cache_hits": int(self.stats["prefix_cache_hits"]),
                "cached_prompt_tokens": int(self.stats["cached_prompt_tokens"]),
                "max_concurrent_bank1_slots": int(self.stats["max_concurrent_bank1_slots"]),
                "rl_bank1_requests": int(self.stats["rl_bank1_requests"]),
            }
        if self.disk_store is not None:
            out.update(self.disk_store.snapshot_stats())
        else:
            out.update({
                "disk_kv_dir": "",
                "disk_kv_files": 0,
                "disk_kv_gib": 0.0,
                "disk_saves": 0,
                "disk_revivals": 0,
                "disk_revived_tokens": 0,
                "disk_stale_pruned": 0,
            })
        return out

    def snapshot_stats(self) -> Dict[str, Any]:
        with self._cond:
            out = dict(self.stats)
            a0 = self._b0_active
            b1_act = len(self._b1_active) + len(self._b1_prefilling)
            n_run = (1 if a0 is not None else 0) + b1_act
            p0 = len(self._b0_pending)
            p1 = len(self._b1_pending)
            t0 = (a0.prompt_len + a0.total_emitted) if a0 is not None else 0
            t1_sum = 0
            t1_max = 0
            for r in self._b1_active.values():
                tt = len(r.prompt_ids) + r.emitted_count
                t1_sum += tt
                t1_max = max(t1_max, tt)
            for st in self._b1_prefilling.values():
                tt = len(st["req"].prompt_ids)
                t1_sum += tt
                t1_max = max(t1_max, tt)
            out["active_banks"] = n_run
            out["active_bank0"] = a0 is not None
            out["active_bank1"] = b1_act > 0
            out["active_bank1_slots"] = len(self._b1_active)
            out["allocated_bank1_slots"] = self._b1_alloc_count_locked()
            out["bank0_phase"] = a0.phase if a0 is not None else "idle"
            out["bank1_phase"] = "decoding" if self._b1_active else ("prefilling" if self._b1_prefilling else "idle")
            out["pending_bank0"] = p0
            out["pending_bank1"] = p1
            out["pending_requests"] = p0 + p1
            out["in_use_tokens"] = t0 + t1_sum
            out["max_seq_tokens"] = max(t0, t1_max)
            return out

    def submit_stream(
        self,
        bank: int,
        priority: int,
        prompt_ids: List[int],
        max_tokens: int,
        eos_id: int,
        temperature: float,
        top_p: float,
        seed: int,
        image_spans: Optional[List[ImageSpan]] = None,
        pin_ckpt: bool = False,
        emit_queued_cb: Any = None,
        timing_info: Optional[Dict[str, float]] = None,
        stochastic_halt: bool = False,
        disable_spec: bool = False,
    ):
        if bank == 0 or image_spans:
            with self._cond:
                self._seq += 1
                req0 = _DBRequest(
                    bank=0,
                    priority=int(priority),
                    seq=self._seq,
                    prompt_ids=prompt_ids,
                    max_tokens=max_tokens,
                    eos_id=eos_id,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                    image_spans=image_spans,
                    pin_ckpt=pin_ckpt,
                )
                self.stats["total_requests"] += 1
                self.stats["total_bank0_requests"] += 1
                heapq.heappush(self._b0_pending, (req0.priority, req0.seq, req0))
                self._cond.notify_all()
            wait_recorded = False
            try:
                while True:
                    if emit_queued_cb is not None and not wait_recorded:
                        try:
                            ev = req0.out_q.get(timeout=0.25)
                        except queue.Empty:
                            if req0.phase == "queued":
                                if not emit_queued_cb():
                                    return
                            continue
                    else:
                        ev = req0.out_q.get()
                    if not wait_recorded:
                        wait_recorded = True
                        if timing_info is not None:
                            timing_info["lock_wait_ms"] = max(0.0, (req0.admitted_at - req0.submitted_at) * 1000.0)
                    yield ev
                    if ev[0] in ("DONE", "ERR"):
                        return
            finally:
                with self._cond:
                    req0.cancelled = True
                    for idx, (_pr, _sq, item) in enumerate(self._b0_pending):
                        if item is req0:
                            self._b0_pending.pop(idx)
                            heapq.heapify(self._b0_pending)
                            break
                    self._cond.notify_all()
            return

        # Bank 1 Elastic Subagent Pool request
        submitted_at = time.monotonic()
        req1 = _CBRequest(
            prompt_ids,
            max_tokens,
            eos_id,
            temperature,
            top_p,
            seed,
            stochastic_halt=stochastic_halt,
            disable_spec=disable_spec,
        )
        with self._cond:
            self._seq += 1
            self.stats["total_requests"] += 1
            self.stats["total_bank1_requests"] += 1
            if stochastic_halt or disable_spec:
                self.stats["rl_bank1_requests"] += 1
            self._b1_idle_since = None
            heapq.heappush(self._b1_pending, (int(priority), self._seq, req1))
            self._cond.notify_all()
        wait_recorded = False
        try:
            while True:
                if emit_queued_cb is not None and not wait_recorded:
                    try:
                        ev = req1.out_q.get(timeout=0.25)
                    except queue.Empty:
                        if not emit_queued_cb():
                            return
                        continue
                else:
                    ev = req1.out_q.get()
                if not wait_recorded:
                    wait_recorded = True
                    if timing_info is not None:
                        timing_info["lock_wait_ms"] = max(0.0, (time.monotonic() - submitted_at) * 1000.0)
                yield ev
                if ev[0] in ("DONE", "ERR"):
                    return
        finally:
            with self._cond:
                req1.cancelled = True
                for idx, (_pr, _sq, item) in enumerate(self._b1_pending):
                    if item is req1:
                        self._b1_pending.pop(idx)
                        heapq.heapify(self._b1_pending)
                        break
                self._cond.notify_all()

    def _save_b1_slot_worker_locked(self, slot: int, tokens: List[int], session_key: str) -> bool:
        """Save a Bank-1 slot atomically to disk_kv_dir (caller holds self.worker.lock)."""
        if self.disk_store is None or not self.disk_store.enabled or len(tokens) < self.DISK_SAVE_MIN_POS:
            return False
        if not hasattr(self.worker, "_save_slot_kv_unlocked"):
            return False
        fpath = self.disk_store.path_for_session(session_key)
        try:
            res = self.worker._save_slot_kv_unlocked(slot, fpath)
            saved_pos = int(res.get("pos", 0))
            saved_bytes = int(res.get("bytes", 0))
            if saved_pos > 0:
                self.disk_store.record_saved(fpath, tokens[:saved_pos], saved_bytes, session_key)
                with self._cond:
                    self._b1_dirty[slot] = False
                    self._b1_last_saved_pos[slot] = saved_pos
                return True
        except Exception as e:
            sys.stderr.write(f"[inkd-b1-disk] SAVE_SLOT_KV slot={slot} failed: {e}\n")
        return False

    def _free_b1_slot_worker_locked(self, slot: int, promote: bool = False) -> None:
        """Flush dirty slot to disk then free its VRAM (caller holds self.worker.lock)."""
        with self._cond:
            if not self._b1_allocated[slot]:
                return
            dirty = self._b1_dirty[slot]
            toks = list(self._b1_cache[slot])
            skey = self._b1_session_key[slot] or self._new_session_key_locked(toks)
        if dirty and len(toks) >= self.DISK_SAVE_MIN_POS:
            self._save_b1_slot_worker_locked(slot, toks, skey)
        pr_b = 0
        if hasattr(self.worker, "_elastic_free_slot_unlocked"):
            res = self.worker._elastic_free_slot_unlocked(slot, promote=promote)
            pr_b = int(res.get("promoted_bytes", 0))
        with self._cond:
            self._b1_allocated[slot] = False
            self._b1_ring[slot] = 0
            self._b1_cache[slot] = []
            self._b1_dirty[slot] = False
            self._b1_last_saved_pos[slot] = 0
            self._b1_session_key[slot] = ""
            self._b1_last_used[slot] = 0
            self._b1_halt_mode[slot] = -1
            self._b1_ephemeral[slot] = False
            self.stats["scale_downs"] += 1
            self.stats["vram_promoted_bytes"] += pr_b

    def _ensure_b1_slot_ring_worker_locked(self, slot: int, need_tokens: int, protected: set) -> bool:
        """Allocate or grow Bank-1 `slot` to fit `need_tokens` under `total_context` (caller holds worker.lock)."""
        want_ring = self._pow2_ring(need_tokens)
        if want_ring > self.total_context:
            return False
        with self._cond:
            cur_alloc = self._b1_allocated[slot]
            cur_ring = self._b1_ring[slot] if cur_alloc else 0
            if cur_alloc and cur_ring >= want_ring:
                return True
            delta = want_ring - cur_ring
            tot_now = self._b1_total_ring_locked()
            idle_victims = [
                s
                for s in range(self.max_slots)
                if s != slot
                and self._b1_allocated[s]
                and s not in self._b1_active
                and s not in self._b1_prefilling
                and s not in protected
            ]
            idle_victims.sort(key=lambda s: (self._b1_last_used[s], s))

        # Evict idle LRU Bank-1 slots (saving dirty ones to disk first!) if total_context budget would be exceeded
        if tot_now + delta > self.total_context:
            for v in idle_victims:
                self._free_b1_slot_worker_locked(v, promote=False)
                with self._cond:
                    if self._b1_total_ring_locked() + delta <= self.total_context:
                        break
            with self._cond:
                if self._b1_total_ring_locked() + delta > self.total_context:
                    return False

        ev_b = 0
        eff_ring = want_ring
        if hasattr(self.worker, "_elastic_alloc_slot_unlocked"):
            res = self.worker._elastic_alloc_slot_unlocked(slot, want_ring)
            eff_ring = int(res.get("ring", want_ring))
            ev_b = int(res.get("evicted_bytes", 0))
        with self._cond:
            was_alloc = self._b1_allocated[slot]
            self._b1_allocated[slot] = True
            self._b1_ring[slot] = eff_ring
            if not was_alloc:
                self.stats["scale_ups"] += 1
            self.stats["vram_evicted_bytes"] += ev_b
        return True

    def _do_idle_reclaim_all(self) -> Dict[str, Any]:
        """Flush dirty Bank-1 slots to disk, free all Bank-1 slots (K->0), and promote VRAM experts."""
        with self.worker.lock:
            for s in range(self.max_slots):
                with self._cond:
                    if not self._b1_allocated[s]:
                        continue
                    dirty = self._b1_dirty[s]
                    toks = list(self._b1_cache[s])
                    skey = self._b1_session_key[s] or self._new_session_key_locked(toks)
                if dirty and len(toks) >= self.DISK_SAVE_MIN_POS:
                    self._save_b1_slot_worker_locked(s, toks, skey)

            freed_slots = 0
            prom_b = 0
            vram_exp = 0
            if hasattr(self.worker, "_elastic_reclaim_all_unlocked"):
                res = self.worker._elastic_reclaim_all_unlocked()
                freed_slots = int(res.get("freed_slots", 0))
                prom_b = int(res.get("promoted_bytes", 0))
                vram_exp = int(res.get("vram_experts", 0))
            elif hasattr(self.worker, "_promote_vram_unlocked"):
                res = self.worker._promote_vram_unlocked(0)
                prom_b = int(res.get("promoted_bytes", 0))
                vram_exp = int(res.get("vram_experts", 0))

            with self._cond:
                actual_freed = 0
                for s in range(self.max_slots):
                    if self._b1_allocated[s]:
                        actual_freed += 1
                    self._b1_allocated[s] = False
                    self._b1_ring[s] = 0
                    self._b1_cache[s] = []
                    self._b1_dirty[s] = False
                    self._b1_session_key[s] = ""
                    self._b1_last_used[s] = 0
                    self._b1_halt_mode[s] = -1
                    self._b1_ephemeral[s] = False
                self._b1_idle_since = None
                self.stats["scale_downs"] += max(freed_slots, actual_freed)
                self.stats["vram_promoted_bytes"] += prom_b
            return {
                "shrunk": (freed_slots > 0 or prom_b > 0),
                "freed_slots": max(freed_slots, actual_freed),
                "promoted_bytes": prom_b,
                "vram_experts": vram_exp,
                "global_ring": self.worker.max_context,
            }

    def _plan_b1_assignments_worker_locked(
        self,
        max_new: int,
    ) -> List[Tuple[_CBRequest, int, bool, List[int], int, str]]:
        """Assign pending Bank-1 requests to free slots with VRAM prefix hit -> Disk revival -> Cold scale-up.

        Enforces `sum(allocated_rings) <= total_context`. Caller holds `self.worker.lock`.
        Returns list of `(req, slot, append, delta, cached_tok, session_key)`.
        """
        with self._cond:
            free_slots = [
                s for s in range(self.max_slots) if s not in self._b1_active and s not in self._b1_prefilling
            ]
            if not free_slots or not self._b1_pending or max_new <= 0:
                return []
            # Pop up to min(len(free_slots), max_new) non-cancelled candidates
            cands: List[Tuple[int, int, _CBRequest]] = []
            while self._b1_pending and len(cands) < min(len(free_slots), max_new):
                pr, sq, r = heapq.heappop(self._b1_pending)
                if not r.cancelled:
                    cands.append((pr, sq, r))
            if not cands:
                return []

        plan: List[Tuple[_CBRequest, int, bool, List[int], int, str]] = []
        deferred: List[Tuple[int, int, _CBRequest]] = []
        used_slots: set = set()
        assigned_idx: set = set()

        # Pass 1: Greedy longest exact strict VRAM prefix match across free allocated slots
        with self._cond:
            vram_matches: List[Tuple[int, int, int, int]] = []
            for ri, (_pr, _sq, req) in enumerate(cands):
                plen = len(req.prompt_ids)
                for s in free_slots:
                    if not self._b1_allocated[s]:
                        continue
                    cvec = self._b1_cache[s]
                    clen = len(cvec)
                    if 0 < clen < plen and req.prompt_ids[:clen] == cvec:
                        vram_matches.append((clen, self._b1_last_used[s], ri, s))
            vram_matches.sort(key=lambda x: (x[0], x[1]), reverse=True)

        for clen, _lru, ri, s in vram_matches:
            if ri in assigned_idx or s in used_slots:
                continue
            pr, sq, req = cands[ri]
            need = len(req.prompt_ids) + 4
            if need > self.total_context or self._pow2_ring(need) > self.total_context:
                assigned_idx.add(ri)
                req.out_q.put(("ERR", f"prompt exceeds elastic bank1 total_context ({len(req.prompt_ids)} >= {self.total_context})"))
                continue
            if not self._ensure_b1_slot_ring_worker_locked(s, need, protected=used_slots):
                continue
            with self._cond:
                skey = self._b1_session_key[s] or self._new_session_key_locked(req.prompt_ids)
                self._b1_session_key[s] = skey
            assigned_idx.add(ri)
            used_slots.add(s)
            plan.append((req, s, True, req.prompt_ids[clen:], clen, skey))

        # Pass 2: Remaining candidates -> check Disk KV Revival first, else cold slot scale-up / reuse
        for ri, (pr, sq, req) in enumerate(cands):
            if ri in assigned_idx:
                continue
            need = len(req.prompt_ids) + 4
            if need > self.total_context or self._pow2_ring(need) > self.total_context:
                req.out_q.put(("ERR", f"prompt exceeds elastic bank1 total_context ({len(req.prompt_ids)} >= {self.total_context})"))
                continue

            with self._cond:
                rem_slots = [s for s in free_slots if s not in used_slots]
                # Prefer unallocated slots for scale-up if budget allows, else empty/coldest LRU idle slot!
                rem_slots.sort(
                    key=lambda s: (
                        0 if not self._b1_allocated[s] else (1 if len(self._b1_cache[s]) == 0 else 2),
                        self._b1_last_used[s],
                        s,
                    )
                )
            if not rem_slots:
                deferred.append((pr, sq, req))
                continue

            # Try Disk KV Revival if enabled
            disk_hit = self.disk_store.find_best_prefix(req.prompt_ids) if self.disk_store is not None else None
            chosen_slot = rem_slots[0]

            # If reusing an idle dirty slot, flush it to disk before overwriting
            with self._cond:
                if self._b1_allocated[chosen_slot] and self._b1_dirty[chosen_slot]:
                    old_toks = list(self._b1_cache[chosen_slot])
                    old_key = self._b1_session_key[chosen_slot] or self._new_session_key_locked(old_toks)
                else:
                    old_toks = []
                    old_key = ""
            if len(old_toks) >= self.DISK_SAVE_MIN_POS:
                self._save_b1_slot_worker_locked(chosen_slot, old_toks, old_key)

            # Check budget & allocate/grow chosen_slot
            if not self._ensure_b1_slot_ring_worker_locked(chosen_slot, need, protected=used_slots):
                deferred.append((pr, sq, req))
                continue

            revived = False
            if disk_hit is not None and hasattr(self.worker, "_load_slot_kv_unlocked"):
                dpath = str(disk_hit["path"])
                dlen = int(disk_hit["pos"])
                want_r = self._pow2_ring(need)
                try:
                    lres = self.worker._load_slot_kv_unlocked(chosen_slot, dpath, min_ring=want_r)
                    if lres.get("status") == "ok" and int(lres.get("pos", 0)) == dlen:
                        with self._cond:
                            self._b1_allocated[chosen_slot] = True
                            self._b1_ring[chosen_slot] = int(lres.get("ring", want_r))
                            self._b1_cache[chosen_slot] = list(disk_hit["tokens"])
                            self._b1_dirty[chosen_slot] = False
                            self._b1_last_saved_pos[chosen_slot] = dlen
                            skey = str(disk_hit.get("session_key") or self._new_session_key_locked(req.prompt_ids))
                            self._b1_session_key[chosen_slot] = skey
                        assert self.disk_store is not None
                        self.disk_store.record_revival(dpath, dlen)
                        used_slots.add(chosen_slot)
                        plan.append((req, chosen_slot, True, req.prompt_ids[dlen:], dlen, skey))
                        revived = True
                    elif lres.get("status") == "stale":
                        assert self.disk_store is not None
                        self.disk_store.prune_entry(dpath, is_stale=True)
                except Exception as e:
                    sys.stderr.write(f"[inkd-b1-disk] LOAD_SLOT_KV slot={chosen_slot} failed, falling back to cold: {e}\n")
                    if self.disk_store is not None:
                        self.disk_store.prune_entry(dpath, is_stale=True)

            if not revived:
                with self._cond:
                    skey = self._new_session_key_locked(req.prompt_ids)
                    self._b1_session_key[chosen_slot] = skey
                    self._b1_dirty[chosen_slot] = False
                    self._b1_last_saved_pos[chosen_slot] = 0
                used_slots.add(chosen_slot)
                plan.append((req, chosen_slot, False, req.prompt_ids, 0, skey))

        if deferred:
            with self._cond:
                for item in deferred:
                    heapq.heappush(self._b1_pending, item)
        return plan

    def _pick_action_locked(self) -> Optional[Tuple[Any, ...]]:
        # 1. Immediately abort cancelled Bank 0 or prune cancelled Bank 1 requests
        if self._b0_active is not None and self._b0_active.cancelled:
            return ("B0_ABORT", 0, self._b0_active)
        for sl in list(self._b1_active.keys()):
            if self._b1_active[sl].cancelled:
                self._b1_active.pop(sl, None)
        for sl in list(self._b1_prefilling.keys()):
            if self._b1_prefilling[sl]["req"].cancelled:
                self._b1_prefilling.pop(sl, None)

        # 2. Check Bank-1 idle reclaim timer when Bank 1 is completely idle and holds allocated VRAM slots
        b1_busy = bool(self._b1_active) or bool(self._b1_prefilling) or bool(self._b1_pending)
        if not b1_busy and self._b1_alloc_count_locked() > 0:
            now = time.monotonic()
            if self._b1_idle_since is None:
                self._b1_idle_since = now
            elif (now - self._b1_idle_since) >= self.idle_reclaim_s:
                return ("B1_RECLAIM", 1)
        elif b1_busy:
            self._b1_idle_since = None

        # 3. Admit Bank 0 immediately if Bank 0 is idle and has pending work
        if self._pause_waiters == 0 and self._drain_waiters == 0:
            if self._b0_active is None and self._b0_pending:
                while self._b0_pending:
                    _pr, _sq, cand = heapq.heappop(self._b0_pending)
                    if not cand.cancelled:
                        return ("B0_OPEN", 0, cand)

        a0 = self._b0_active
        can_b1_admit = (
            self._pause_waiters == 0
            and self._drain_waiters == 0
            and bool(self._b1_pending)
            and (len(self._b1_active) + len(self._b1_prefilling)) < self.max_slots
        )
        b1_has_work = bool(self._b1_active) or bool(self._b1_prefilling) or can_b1_admit

        if a0 is None and not b1_has_work:
            return None

        if a0 is not None and not b1_has_work:
            self._dec_fg_run = 0
            self._dec_bg_run = 0
            self._fg_pf_run = 0
            self._fg_dec_vs_bg_pf = 0
            if a0.phase == "prefilling":
                return ("B0_PREFILL", 0, a0, self.full_chunk, False)
            return ("B0_STEP", 0, a0, False)

        if a0 is None and b1_has_work:
            self._dec_fg_run = 0
            self._dec_bg_run = 0
            self._fg_pf_run = 0
            self._fg_dec_vs_bg_pf = 0
            return ("B1_TURN", 1, False)

        # BOTH Bank 0 AND Bank 1 are concurrently active!
        assert a0 is not None
        if a0.phase == "prefilling":
            if self._fg_pf_run < 2:
                self._fg_pf_run += 1
                return ("B0_PREFILL", 0, a0, self.fg_prefill_chunk_busy, True)
            self._fg_pf_run = 0
            return ("B1_TURN", 1, True)

        self._fg_pf_run = 0
        # Bank 0 is decoding: if Bank 1 only has cold prefill (no active decoders yet), run fg_steps_per_bg_pf:1
        if not self._b1_active:
            if self._fg_dec_vs_bg_pf < self.fg_steps_per_bg_pf:
                self._fg_dec_vs_bg_pf += 1
                return ("B0_STEP", 0, a0, True)
            self._fg_dec_vs_bg_pf = 0
            return ("B1_TURN", 1, True)

        # Both Bank 0 and Bank 1 are decoding: weighted fg_steps : bg_steps (default 2:1)!
        self._fg_dec_vs_bg_pf = 0
        if self._dec_fg_run < self.fg_steps:
            self._dec_fg_run += 1
            return ("B0_STEP", 0, a0, True)
        self._dec_bg_run += 1
        if self._dec_bg_run >= self.bg_steps:
            self._dec_fg_run = 0
            self._dec_bg_run = 0
        return ("B1_TURN", 1, True)

    def _run_loop(self) -> None:
        while True:
            action: Optional[Tuple[Any, ...]] = None
            with self._cond:
                while not self._stopped:
                    if self._exclusive_active or self._pause_waiters > 0:
                        self._cond.wait()
                        continue
                    action = self._pick_action_locked()
                    if action is not None:
                        self._in_worker = True
                        break
                    # Wait with exact idle reclaim deadline if Bank 1 holds idle allocated slots
                    if self._b1_idle_since is not None and self._b1_alloc_count_locked() > 0:
                        rem = self.idle_reclaim_s - (time.monotonic() - self._b1_idle_since)
                        if rem <= 0.0:
                            continue
                        self._cond.wait(timeout=rem)
                    else:
                        self._cond.wait()
                if self._stopped:
                    return

            assert action is not None
            try:
                kind = action[0]
                bank = int(action[1])
                if self._last_bank_exec >= 0 and self._last_bank_exec != bank:
                    with self._cond:
                        self.stats["total_bank_switches"] += 1
                self._last_bank_exec = bank

                if kind == "B1_RECLAIM":
                    self._do_idle_reclaim_all()
                elif kind == "B0_ABORT":
                    req0: _DBRequest = action[2]
                    try:
                        with self.worker.lock:
                            self.worker._bank_abort_unlocked(0)
                    except Exception as e:
                        sys.stderr.write(f"[inkd-elastic] BANK_ABORT b0 error: {e}\n")
                    with self._cond:
                        if self._b0_active is req0:
                            self._b0_active = None
                        self.stats["total_aborts"] += 1
                elif kind == "B0_OPEN":
                    req0 = action[2]
                    req0.admitted_at = time.monotonic()
                    try:
                        with self.worker.lock:
                            info = self.worker._bank_open_unlocked(
                                0,
                                req0.prompt_ids,
                                req0.max_tokens,
                                req0.eos_id,
                                req0.temperature,
                                req0.top_p,
                                req0.seed,
                                image_spans=req0.image_spans,
                                pin_ckpt=req0.pin_ckpt,
                            )
                        req0.image_spans = None
                        req0.cached_n = int(info["cached_n"])
                        req0.cache_src = str(info["cache_src"])
                        req0.phase = "prefilling"
                        with self._cond:
                            self._b0_active = req0
                        req0.out_q.put((
                            "PREFILL_PROG",
                            req0.cached_n,
                            req0.prompt_len,
                            req0.cached_n,
                            req0.cache_src,
                            0.0,
                            -1,
                        ))
                    except Exception as e:
                        req0.out_q.put(("ERR", str(e)))
                elif kind == "B0_PREFILL":
                    req0 = action[2]
                    chunk_sz = int(action[3])
                    is_conc = bool(action[4])
                    try:
                        with self.worker.lock:
                            res = self.worker._bank_prefill_unlocked(0, chunk_sz)
                        if is_conc:
                            with self._cond:
                                self.stats["total_concurrent_prefill_slices"] += 1
                        if res[0] == "BPROG":
                            _, _b, done_t, tot_t, cache_t, csrc, tps_v, eta_v = res
                            req0.out_q.put(("PREFILL_PROG", done_t, tot_t, cache_t, csrc, tps_v, eta_v))
                        else:
                            _, _b, tot_t, cache_t, pf_ms, first_tok, is_done, fin_reason = res
                            req0.total_emitted = 1
                            req0.out_q.put((
                                "PREFILL_PROG",
                                tot_t,
                                tot_t,
                                cache_t,
                                req0.cache_src,
                                (tot_t - cache_t) / max(pf_ms / 1000.0, 1e-4) if tot_t > cache_t else 0.0,
                                0,
                            ))
                            req0.out_q.put(("PREFILL", tot_t, cache_t, pf_ms))
                            req0.out_q.put(("TOK", [first_tok]))
                            if is_done:
                                req0.out_q.put(("DONE", fin_reason, 1, 0.0, 0))
                                with self._cond:
                                    if self._b0_active is req0:
                                        self._b0_active = None
                            else:
                                req0.phase = "decoding"
                    except Exception as e:
                        with self._cond:
                            if self._b0_active is req0:
                                self._b0_active = None
                        req0.out_q.put(("ERR", str(e)))
                elif kind == "B0_STEP":
                    req0 = action[2]
                    is_conc = bool(action[3])
                    try:
                        with self.worker.lock:
                            res = self.worker._bank_step_unlocked(0)
                        if is_conc:
                            with self._cond:
                                self.stats["total_concurrent_decode_steps"] += 1
                        _, _b, is_done, fin_reason, tot_emitted, dec_ms, mtp_steps, tids = res
                        req0.total_emitted = tot_emitted
                        if tids:
                            req0.out_q.put(("TOK", tids))
                        if is_done:
                            req0.out_q.put(("DONE", fin_reason, tot_emitted, dec_ms, mtp_steps))
                            with self._cond:
                                if self._b0_active is req0:
                                    self._b0_active = None
                    except Exception as e:
                        with self._cond:
                            if self._b0_active is req0:
                                self._b0_active = None
                        req0.out_q.put(("ERR", str(e)))
                elif kind == "B1_TURN":
                    is_conc = bool(action[2])
                    self._execute_b1_turn(is_concurrent=is_conc)
            finally:
                with self._cond:
                    self._in_worker = False
                    if (
                        not self._b1_active
                        and not self._b1_prefilling
                        and not self._b1_pending
                        and self._b1_alloc_count_locked() > 0
                        and self._b1_idle_since is None
                    ):
                        self._b1_idle_since = time.monotonic()
                    self._cond.notify_all()

    def _execute_b1_turn(self, is_concurrent: bool) -> None:
        can_mixed = (self.mixed_budget > 0) and hasattr(self.worker, "_step_mixed_unlocked")

        # Brief coalesce ONLY when Bank 0 is idle & Bank 1 is cold-starting so concurrent fan-out hits 1 PREFILL_FORK!
        if self.coalesce_s > 0.0 and not is_concurrent:
            with self._cond:
                if (
                    self._b0_active is None
                    and not self._b0_pending
                    and not self._b1_active
                    and not self._b1_prefilling
                    and self._pause_waiters == 0
                    and self._drain_waiters == 0
                    and 0 < len(self._b1_pending) < self.max_slots
                ):
                    deadline = time.monotonic() + self.coalesce_s
                    while (
                        not self._stopped
                        and self._b0_active is None
                        and not self._b0_pending
                        and self._pause_waiters == 0
                        and self._drain_waiters == 0
                        and len(self._b1_pending) < self.max_slots
                    ):
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            break
                        self._cond.wait(timeout=rem)

        with self._cond:
            has_active_or_pf = bool(self._b1_active) or bool(self._b1_prefilling)
            can_admit = (
                self._pause_waiters == 0
                and self._drain_waiters == 0
                and bool(self._b1_pending)
                and (len(self._b1_active) + len(self._b1_prefilling)) < self.max_slots
            )

        # Path A: Bank 1 already has active/prefilling slots & supports STEP_MIXED -> piggyback arrivals!
        if can_mixed and has_active_or_pf:
            if can_admit:
                with self.worker.lock:
                    new_admits = self._plan_b1_assignments_worker_locked(self.max_slots)
                with self._cond:
                    for req, slot, append, delta, cached_tok, skey in new_admits:
                        self._b1_prefilling[slot] = {
                            "req": req,
                            "slot": slot,
                            "append": append,
                            "delta": delta,
                            "offset": 0,
                            "cached_tok": cached_tok,
                            "pf_ms_acc": 0.0,
                            "session_key": skey,
                        }
            with self._cond:
                has_pf = bool(self._b1_prefilling)
                decode_reqs = sorted(self._b1_active.items(), key=lambda kv: kv[0])
            if has_pf:
                self._execute_b1_mixed(decode_reqs, is_concurrent)
                return
            if decode_reqs:
                self._execute_b1_step_batch(decode_reqs, is_concurrent)
                return
            return

        # Path B: Cold-start burst (or worker without STEP_MIXED) -> PREFILL_FORK / FORK_SLOT / PREFILL_MULTI
        if can_admit:
            with self.worker.lock:
                admit_plan = self._plan_b1_assignments_worker_locked(self.max_slots)
            if admit_plan:
                self._execute_b1_admit(admit_plan, is_concurrent)
                return

        with self._cond:
            decode_reqs = sorted(self._b1_active.items(), key=lambda kv: kv[0])
        if decode_reqs:
            self._execute_b1_step_batch(decode_reqs, is_concurrent)

    def _on_b1_req_finished_worker_locked(self, slot: int) -> None:
        """Mark Bank-1 slot dirty on turn completion; only sync-checkpoint to NVMe on first turn or +4K delta.

        Eviction, idle reclaim, and graceful shutdown always flush every dirty slot unconditionally.
        """
        with self._cond:
            if self._b1_ephemeral[slot]:
                self._b1_dirty[slot] = False
                return
            toks = list(self._b1_cache[slot])
            skey = self._b1_session_key[slot] or self._new_session_key_locked(toks)
            self._b1_session_key[slot] = skey
            last_saved = self._b1_last_saved_pos[slot]
            is_big = len(toks) >= self.DISK_SAVE_MIN_POS
            self._b1_dirty[slot] = is_big and (len(toks) != last_saved)
            should_ckpt = is_big and (last_saved == 0 or (len(toks) - last_saved) >= self.DISK_SAVE_DELTA_POS)
        if should_ckpt:
            self._save_b1_slot_worker_locked(slot, toks, skey)

    def _sync_b1_slot_halt_worker_locked(self, slot: int, stochastic_halt: bool, ephemeral: bool = False) -> None:
        self._b1_ephemeral[slot] = bool(ephemeral)
        desired = 1 if stochastic_halt else -1
        if self._b1_halt_mode[slot] == desired:
            return
        if hasattr(self.worker, "_set_slot_halt_unlocked"):
            self.worker._set_slot_halt_unlocked(1, slot, desired)
        self._b1_halt_mode[slot] = desired

    @staticmethod
    def _tok_ev_single(tok_id: int, r: Dict[str, Any]) -> Tuple[Any, ...]:
        lps = [float(r["logprob"])] if "logprob" in r else []
        pls = [float(r["p_loop"])] if "p_loop" in r else []
        las = [int(r["loop_action"])] if "loop_action" in r else []
        return ("TOK", [tok_id], lps, pls, las)

    def _execute_b1_mixed(self, decode_reqs: List[Tuple[int, _CBRequest]], is_concurrent: bool) -> None:
        with self._cond:
            rem_budget = max(1, self.mixed_budget - len(decode_reqs))
            pf_ordered = sorted(
                self._b1_prefilling.values(),
                key=lambda st: (len(st["delta"]) - st["offset"], st["slot"]),
            )
            pf_slices: List[Dict[str, Any]] = []
            for st in pf_ordered:
                if rem_budget <= 0:
                    break
                off = st["offset"]
                rem_toks = len(st["delta"]) - off
                if rem_toks <= 0:
                    continue
                take = min(rem_toks, rem_budget)
                base_append = st["append"] if (off == 0) else True
                is_last = (off + take == len(st["delta"]))
                mode = ("A" if is_last else "a") if base_append else ("P" if is_last else "p")
                pf_slices.append({
                    "st": st,
                    "slot": st["slot"],
                    "mode": mode,
                    "base_append": base_append,
                    "is_last": is_last,
                    "offset": off,
                    "tokens": st["delta"][off : off + take],
                })
                rem_budget -= take

        # Grow any decoding slot approaching its ring boundary before STEP_MIXED
        protected_set = {sl for sl, _ in decode_reqs} | {slc["slot"] for slc in pf_slices}
        surviving_decode: List[Tuple[int, _CBRequest]] = []
        finished_slots_to_save: List[int] = []
        pending_done_events: List[Tuple[_CBRequest, Tuple[Any, ...]]] = []

        mixed_items: List[Dict[str, Any]] = []
        with self.worker.lock:
            for slot, req in decode_reqs:
                if not self._ensure_b1_slot_ring_worker_locked(slot, req.cur_pos + 2, protected=protected_set):
                    dec_ms = (time.monotonic() - req.t_dec0) * 1000.0
                    pending_done_events.append((req, ("DONE", "length", req.emitted_count, dec_ms, 0)))
                    with self._cond:
                        self._b1_active.pop(slot, None)
                    finished_slots_to_save.append(slot)
                    continue
                surviving_decode.append((slot, req))
                mixed_items.append({
                    "slot": slot,
                    "mode": "D",
                    "temperature": req.temperature,
                    "top_p": req.top_p,
                    "seed": req.seed,
                    "token_ids": [req.cur_tok],
                })
            for slc in pf_slices:
                req = slc["st"]["req"]
                mixed_items.append({
                    "slot": slc["slot"],
                    "mode": slc["mode"],
                    "temperature": req.temperature,
                    "top_p": req.top_p,
                    "seed": req.seed,
                    "token_ids": slc["tokens"],
                })
            if not mixed_items:
                for fs in finished_slots_to_save:
                    self._on_b1_req_finished_worker_locked(fs)
                for req_d, ev_d in pending_done_events:
                    req_d.out_q.put(ev_d)
                return
            for slot, req in surviving_decode:
                self._sync_b1_slot_halt_worker_locked(slot, req.stochastic_halt, ephemeral=(req.stochastic_halt or req.disable_spec))
            for slc in pf_slices:
                req_pf = slc["st"]["req"]
                self._sync_b1_slot_halt_worker_locked(slc["slot"], req_pf.stochastic_halt, ephemeral=(req_pf.stochastic_halt or req_pf.disable_spec))
            try:
                step_ms, step_res = self.worker._step_mixed_unlocked(mixed_items)
            except Exception as e:
                with self._cond:
                    for slot, req in surviving_decode:
                        self._b1_active.pop(slot, None)
                        self._b1_cache[slot] = []
                        req.out_q.put(("ERR", str(e)))
                    for slc in pf_slices:
                        slot = slc["slot"]
                        self._b1_prefilling.pop(slot, None)
                        self._b1_cache[slot] = []
                        slc["st"]["req"].out_q.put(("ERR", str(e)))
                for req_d, ev_d in pending_done_events:
                    req_d.out_q.put(ev_d)
                return

            res_by_slot = {int(r["slot"]): r for r in step_res}
            now = time.monotonic()
            with self._cond:
                self.stats["step_mixed_calls"] += 1
                if is_concurrent:
                    self.stats["total_concurrent_prefill_slices"] += 1
                    if surviving_decode:
                        self.stats["total_concurrent_decode_steps"] += 1
                for slot, req in surviving_decode:
                    r = res_by_slot[slot]
                    self._b1_cache[slot].append(req.cur_tok)
                    self._b1_dirty[slot] = len(self._b1_cache[slot]) >= self.DISK_SAVE_MIN_POS
                    self._lru_tick += 1
                    self._b1_last_used[slot] = self._lru_tick

                    nt = int(r["next_token_id"])
                    req.cur_tok = nt
                    req.cur_pos = int(r.get("pos", req.cur_pos + 1))
                    req.emitted_count += 1
                    req.out_q.put(self._tok_ev_single(nt, r))

                    if nt == req.eos_id:
                        dec_ms = (now - req.t_dec0) * 1000.0
                        pending_done_events.append((req, ("DONE", "stop", req.emitted_count, dec_ms, 0)))
                        self._b1_active.pop(slot, None)
                        finished_slots_to_save.append(slot)
                    elif req.emitted_count >= req.max_tokens or req.cur_pos + 2 >= self.total_context:
                        dec_ms = (now - req.t_dec0) * 1000.0
                        pending_done_events.append((req, ("DONE", "length", req.emitted_count, dec_ms, 0)))
                        self._b1_active.pop(slot, None)
                        finished_slots_to_save.append(slot)
                    elif req.cancelled:
                        self._b1_active.pop(slot, None)
                        finished_slots_to_save.append(slot)

                for slc in pf_slices:
                    slot = slc["slot"]
                    st = slc["st"]
                    req = st["req"]
                    r = res_by_slot[slot]
                    toks = slc["tokens"]
                    if slc["base_append"]:
                        self._b1_cache[slot].extend(toks)
                    else:
                        self._b1_cache[slot] = list(toks)
                    self._b1_dirty[slot] = len(self._b1_cache[slot]) >= self.DISK_SAVE_MIN_POS
                    self._lru_tick += 1
                    self._b1_last_used[slot] = self._lru_tick
                    st["offset"] = slc["offset"] + len(toks)
                    st["pf_ms_acc"] += step_ms

                    if slc["is_last"]:
                        self._b1_prefilling.pop(slot, None)
                        cached_tok = int(st["cached_tok"])
                        if cached_tok > 0:
                            self.stats["prefix_cache_hits"] += 1
                            self.stats["cached_prompt_tokens"] += cached_tok
                        ft = int(r["next_token_id"])
                        req.slot = slot
                        req.cur_tok = ft
                        req.cur_pos = int(r["pos"])
                        req.emitted_count = 1
                        req.t_dec0 = now
                        req.out_q.put(("PREFILL", len(req.prompt_ids), cached_tok, float(st["pf_ms_acc"])))
                        req.out_q.put(self._tok_ev_single(ft, r))
                        if ft == req.eos_id:
                            pending_done_events.append((req, ("DONE", "stop", 1, 0.0, 0)))
                            finished_slots_to_save.append(slot)
                        elif req.max_tokens <= 1 or req.cur_pos + 2 >= self.total_context:
                            pending_done_events.append((req, ("DONE", "length", 1, 0.0, 0)))
                            finished_slots_to_save.append(slot)
                        elif not req.cancelled:
                            self._b1_active[slot] = req
                if len(self._b1_active) > self.stats["max_concurrent_bank1_slots"]:
                    self.stats["max_concurrent_bank1_slots"] = len(self._b1_active)

            for fs in finished_slots_to_save:
                self._on_b1_req_finished_worker_locked(fs)
            for req_d, ev_d in pending_done_events:
                req_d.out_q.put(ev_d)

    def _execute_b1_admit(
        self,
        admit_plan: List[Tuple[_CBRequest, int, bool, List[int], int, str]],
        is_concurrent: bool,
    ) -> None:
        can_prefill_fork = hasattr(self.worker, "_prefill_fork_unlocked")
        can_fork = hasattr(self.worker, "_fork_slot_unlocked")
        has_multi = hasattr(self.worker, "_prefill_multi_unlocked")

        cold_indices = [i for i, it in enumerate(admit_plan) if not it[2]]
        warm_indices = [i for i, it in enumerate(admit_plan) if it[2]]

        exact_fork_groups: List[List[int]] = []
        phase1_cold_items: List[Dict[str, Any]] = []
        phase1_capture_slots: set = set()
        fork_ops: List[Tuple[int, List[int]]] = []
        phase2_append_items: List[Dict[str, Any]] = []
        fork_ops_count = 0
        fork_saved_tokens = 0
        used_dedup = False

        if (can_prefill_fork or can_fork) and len(cold_indices) >= 2:
            by_prompt: Dict[Tuple[int, ...], List[int]] = {}
            for idx in cold_indices:
                by_prompt.setdefault(tuple(admit_plan[idx][0].prompt_ids), []).append(idx)

            distinct_cold: List[int] = []
            for _key, grp in by_prompt.items():
                p_len = len(admit_plan[grp[0]][0].prompt_ids)
                if len(grp) >= 2 and p_len >= 16 and can_prefill_fork:
                    exact_fork_groups.append(grp)
                    fork_ops_count += len(grp) - 1
                    fork_saved_tokens += (len(grp) - 1) * p_len
                    used_dedup = True
                else:
                    distinct_cold.extend(grp)

            rem_cold = list(distinct_cold)
            if can_fork and len(rem_cold) >= 2:
                while len(rem_cold) >= 2:
                    best_lcp = 0
                    best_a = -1
                    best_b = -1
                    for ai in range(len(rem_cold)):
                        pa = admit_plan[rem_cold[ai]][0].prompt_ids
                        for bi in range(ai + 1, len(rem_cold)):
                            pb = admit_plan[rem_cold[bi]][0].prompt_ids
                            lim = min(len(pa), len(pb)) - 1
                            if lim < self.shared_prefix_min or lim <= best_lcp:
                                continue
                            lcp = 0
                            while lcp < lim and pa[lcp] == pb[lcp]:
                                lcp += 1
                            if lcp >= self.shared_prefix_min and lcp > best_lcp:
                                best_lcp = lcp
                                best_a = rem_cold[ai]
                                best_b = rem_cold[bi]
                    if best_a < 0:
                        break
                    pref = admit_plan[best_a][0].prompt_ids[:best_lcp]
                    cluster = [best_a, best_b]
                    for idx in rem_cold:
                        if idx == best_a or idx == best_b:
                            continue
                        pi = admit_plan[idx][0].prompt_ids
                        if len(pi) > best_lcp and pi[:best_lcp] == pref:
                            cluster.append(idx)
                    cset = set(cluster)
                    rem_cold = [idx for idx in rem_cold if idx not in cset]
                    lead_req, lead_slot = admit_plan[cluster[0]][0], admit_plan[cluster[0]][1]
                    sib_slots = [admit_plan[i][1] for i in cluster[1:]]
                    phase1_cold_items.append({
                        "slot": lead_slot,
                        "append": False,
                        "temperature": lead_req.temperature,
                        "top_p": lead_req.top_p,
                        "seed": lead_req.seed,
                        "token_ids": pref,
                    })
                    fork_ops.append((lead_slot, sib_slots))
                    fork_ops_count += len(cluster) - 1
                    fork_saved_tokens += (len(cluster) - 1) * best_lcp
                    used_dedup = True
                    for i in cluster:
                        r_i, sl_i = admit_plan[i][0], admit_plan[i][1]
                        phase2_append_items.append({
                            "slot": sl_i,
                            "append": True,
                            "temperature": r_i.temperature,
                            "top_p": r_i.top_p,
                            "seed": r_i.seed,
                            "token_ids": r_i.prompt_ids[best_lcp:],
                        })

            for idx in rem_cold:
                req, slot, _ap, delta, _ct, _sk = admit_plan[idx]
                phase1_cold_items.append({
                    "slot": slot,
                    "append": False,
                    "temperature": req.temperature,
                    "top_p": req.top_p,
                    "seed": req.seed,
                    "token_ids": delta,
                })
                phase1_capture_slots.add(slot)
            for idx in warm_indices:
                req, slot, _ap, delta, _ct, _sk = admit_plan[idx]
                phase2_append_items.append({
                    "slot": slot,
                    "append": True,
                    "temperature": req.temperature,
                    "top_p": req.top_p,
                    "seed": req.seed,
                    "token_ids": delta,
                })

        res_by_slot: Dict[int, Dict[str, Any]] = {}
        pf_ms = 0.0
        multi_calls = 0
        prefill_fork_calls = 0
        finished_slots_to_save: List[int] = []
        pending_done_events: List[Tuple[_CBRequest, Tuple[Any, ...]]] = []

        try:
            with self.worker.lock:
                for req_h, slot_h, _ap_h, _d_h, _ct_h, _sk_h in admit_plan:
                    self._sync_b1_slot_halt_worker_locked(
                        slot_h, req_h.stochastic_halt, ephemeral=(req_h.stochastic_halt or req_h.disable_spec)
                    )
                if used_dedup:
                    def _run_pf_list(items_list: List[Dict[str, Any]], capture_slots: Optional[set]) -> None:
                        nonlocal pf_ms, multi_calls
                        if not items_list:
                            return
                        if len(items_list) > 1 and has_multi:
                            ms_p, rs_p = self.worker._prefill_multi_unlocked(items_list)
                            pf_ms += ms_p
                            multi_calls += 1
                            for r_p in rs_p:
                                sl_p = int(r_p["slot"])
                                if capture_slots is None or sl_p in capture_slots:
                                    res_by_slot[sl_p] = r_p
                        else:
                            for it in items_list:
                                r_p = self.worker._prefill_slot_unlocked(
                                    int(it["slot"]), it["token_ids"], append=bool(it["append"]),
                                    temperature=float(it["temperature"]), top_p=float(it["top_p"]),
                                    seed=int(it["seed"]),
                                )
                                pf_ms += float(r_p["prefill_ms"])
                                sl_p = int(r_p["slot"])
                                if capture_slots is None or sl_p in capture_slots:
                                    res_by_slot[sl_p] = r_p

                    for grp in exact_fork_groups:
                        lead_req, lead_slot = admit_plan[grp[0]][0], admit_plan[grp[0]][1]
                        targets = [
                            {
                                "slot": admit_plan[i][1],
                                "temperature": admit_plan[i][0].temperature,
                                "top_p": admit_plan[i][0].top_p,
                                "seed": admit_plan[i][0].seed,
                            }
                            for i in grp
                        ]
                        ms_pf, _ms_fk, rs_pf = self.worker._prefill_fork_unlocked(
                            lead_slot, lead_req.prompt_ids, targets,
                        )
                        pf_ms += ms_pf
                        prefill_fork_calls += 1
                        for r_p in rs_pf:
                            res_by_slot[int(r_p["slot"])] = r_p

                    _run_pf_list(phase1_cold_items, phase1_capture_slots)
                    for lead_s, sib_slots in fork_ops:
                        self.worker._fork_slot_unlocked(lead_s, sib_slots)
                    _run_pf_list(phase2_append_items, None)
                elif len(admit_plan) > 1 and has_multi:
                    items = [
                        {
                            "slot": slot,
                            "append": append,
                            "temperature": req.temperature,
                            "top_p": req.top_p,
                            "seed": req.seed,
                            "token_ids": delta,
                        }
                        for req, slot, append, delta, _ct, _sk in admit_plan
                    ]
                    pf_ms, results = self.worker._prefill_multi_unlocked(items)
                    multi_calls = 1
                    for r in results:
                        res_by_slot[int(r["slot"])] = r
                else:
                    for req, slot, append, delta, _ct, _sk in admit_plan:
                        r = self.worker._prefill_slot_unlocked(
                            slot, delta, append=append,
                            temperature=req.temperature, top_p=req.top_p, seed=req.seed,
                        )
                        pf_ms += float(r["prefill_ms"])
                        res_by_slot[int(r["slot"])] = r

                now = time.monotonic()
                with self._cond:
                    if is_concurrent:
                        self.stats["total_concurrent_prefill_slices"] += 1
                    self.stats["prefill_multi_calls"] += multi_calls
                    self.stats["prefill_fork_calls"] += prefill_fork_calls
                    self.stats["fork_slot_ops"] += fork_ops_count
                    self.stats["fork_saved_tokens"] += fork_saved_tokens
                    for req, slot, append, delta, cached_tok, _sk in admit_plan:
                        r = res_by_slot[slot]
                        if cached_tok > 0:
                            self.stats["prefix_cache_hits"] += 1
                            self.stats["cached_prompt_tokens"] += cached_tok
                        if append:
                            self._b1_cache[slot].extend(delta)
                        else:
                            self._b1_cache[slot] = list(req.prompt_ids)
                        self._b1_dirty[slot] = len(self._b1_cache[slot]) >= self.DISK_SAVE_MIN_POS
                        self._lru_tick += 1
                        self._b1_last_used[slot] = self._lru_tick

                        ft = int(r["first_token_id"])
                        req.slot = slot
                        req.cur_tok = ft
                        req.cur_pos = int(r["pos"])
                        req.emitted_count = 1
                        req.t_dec0 = now
                        req.out_q.put(("PREFILL", len(req.prompt_ids), cached_tok, float(r.get("prefill_ms", pf_ms))))
                        req.out_q.put(self._tok_ev_single(ft, r))
                        if ft == req.eos_id:
                            pending_done_events.append((req, ("DONE", "stop", 1, 0.0, 0)))
                            finished_slots_to_save.append(slot)
                        elif req.max_tokens <= 1 or req.cur_pos + 2 >= self.total_context:
                            pending_done_events.append((req, ("DONE", "length", 1, 0.0, 0)))
                            finished_slots_to_save.append(slot)
                        elif not req.cancelled:
                            self._b1_active[slot] = req
                    if len(self._b1_active) > self.stats["max_concurrent_bank1_slots"]:
                        self.stats["max_concurrent_bank1_slots"] = len(self._b1_active)

                for fs in finished_slots_to_save:
                    self._on_b1_req_finished_worker_locked(fs)
                for req_d, ev_d in pending_done_events:
                    req_d.out_q.put(ev_d)
        except Exception as e:
            with self._cond:
                for _req, slot, _ap, _d, _ct, _sk in admit_plan:
                    self._b1_cache[slot] = []
            for req, _slot, _ap, _d, _ct, _sk in admit_plan:
                req.out_q.put(("ERR", str(e)))

    def _execute_b1_step_batch(self, decode_reqs: List[Tuple[int, _CBRequest]], is_concurrent: bool) -> None:
        protected_set = {sl for sl, _ in decode_reqs}
        surviving: List[Tuple[int, _CBRequest]] = []
        finished_slots_to_save: List[int] = []
        pending_done_events: List[Tuple[_CBRequest, Tuple[Any, ...]]] = []

        with self.worker.lock:
            use_spec_cfg = (
                bool(getattr(self.worker, "batch_suffix_draft", False))
                and hasattr(self.worker, "_step_batch_spec_unlocked")
            )
            step_margin = 6 if use_spec_cfg else 2
            step_items: List[Dict[str, Any]] = []
            for slot, req in decode_reqs:
                if not self._ensure_b1_slot_ring_worker_locked(slot, req.cur_pos + step_margin, protected=protected_set):
                    dec_ms = (time.monotonic() - req.t_dec0) * 1000.0
                    pending_done_events.append((req, ("DONE", "length", req.emitted_count, dec_ms, 0)))
                    with self._cond:
                        self._b1_active.pop(slot, None)
                    finished_slots_to_save.append(slot)
                    continue
                surviving.append((slot, req))
                step_items.append({
                    "slot": slot,
                    "token_id": req.cur_tok,
                    "temperature": req.temperature,
                    "top_p": req.top_p,
                    "seed": req.seed,
                    "max_emit": max(1, min(req.max_tokens - req.emitted_count, self.total_context - req.cur_pos - 2)),
                })

            if not step_items:
                for fs in finished_slots_to_save:
                    self._on_b1_req_finished_worker_locked(fs)
                for req_d, ev_d in pending_done_events:
                    req_d.out_q.put(ev_d)
                return

            for slot_h, req_h in surviving:
                self._sync_b1_slot_halt_worker_locked(
                    slot_h, req_h.stochastic_halt, ephemeral=(req_h.stochastic_halt or req_h.disable_spec)
                )

            eos_ids = {req.eos_id for _sl, req in surviving}
            use_spec = (
                use_spec_cfg
                and len(eos_ids) == 1
                and not any(req.disable_spec for _sl, req in surviving)
            )
            if use_spec:
                eos_id = next(iter(eos_ids))
                try:
                    spec_res = self.worker._step_batch_spec_unlocked(step_items, eos_id=eos_id)
                except Exception as e:
                    with self._cond:
                        for slot, req in surviving:
                            self._b1_active.pop(slot, None)
                            self._b1_cache[slot] = []
                            req.out_q.put(("ERR", str(e)))
                    for req_d, ev_d in pending_done_events:
                        req_d.out_q.put(ev_d)
                    return

                res_by_slot = {int(r["slot"]): r for r in spec_res}
                now = time.monotonic()
                with self._cond:
                    self.stats["step_batch_calls"] += 1
                    self.stats["spec_steps"] += 1
                    if is_concurrent:
                        self.stats["total_concurrent_decode_steps"] += 1
                    if len(surviving) > self.stats["max_concurrent_bank1_slots"]:
                        self.stats["max_concurrent_bank1_slots"] = len(surviving)
                    for slot, req in surviving:
                        r = res_by_slot[slot]
                        toks = [int(t) for t in r["token_ids"]]
                        if not toks:
                            continue
                        self._b1_cache[slot].append(req.cur_tok)
                        if len(toks) > 1:
                            self._b1_cache[slot].extend(toks[:-1])
                        self._b1_dirty[slot] = len(self._b1_cache[slot]) >= self.DISK_SAVE_MIN_POS
                        self._lru_tick += 1
                        self._b1_last_used[slot] = self._lru_tick

                        req.cur_tok = toks[-1]
                        req.cur_pos += len(toks)
                        req.emitted_count += len(toks)
                        self.stats["spec_tokens_emitted"] += len(toks)
                        req.out_q.put((
                            "TOK",
                            toks,
                            [float(x) for x in (r.get("logprobs") or [])],
                            [float(x) for x in (r.get("p_loops") or [])],
                            [int(x) for x in (r.get("loop_actions") or [])],
                        ))

                        if toks[-1] == req.eos_id:
                            dec_ms = (now - req.t_dec0) * 1000.0
                            pending_done_events.append((req, ("DONE", "stop", req.emitted_count, dec_ms, 0)))
                            self._b1_active.pop(slot, None)
                            finished_slots_to_save.append(slot)
                        elif req.emitted_count >= req.max_tokens or req.cur_pos + 2 >= self.total_context:
                            dec_ms = (now - req.t_dec0) * 1000.0
                            pending_done_events.append((req, ("DONE", "length", req.emitted_count, dec_ms, 0)))
                            self._b1_active.pop(slot, None)
                            finished_slots_to_save.append(slot)
                        elif req.cancelled:
                            self._b1_active.pop(slot, None)
                            finished_slots_to_save.append(slot)

                for fs in finished_slots_to_save:
                    self._on_b1_req_finished_worker_locked(fs)
                for req_d, ev_d in pending_done_events:
                    req_d.out_q.put(ev_d)
                return

            try:
                step_res = self.worker._step_batch_unlocked(step_items)
            except Exception as e:
                with self._cond:
                    for slot, req in surviving:
                        self._b1_active.pop(slot, None)
                        self._b1_cache[slot] = []
                        req.out_q.put(("ERR", str(e)))
                for req_d, ev_d in pending_done_events:
                    req_d.out_q.put(ev_d)
                return

            res_by_slot = {int(r["slot"]): r for r in step_res}
            now = time.monotonic()
            with self._cond:
                self.stats["step_batch_calls"] += 1
                if is_concurrent:
                    self.stats["total_concurrent_decode_steps"] += 1
                if len(surviving) > self.stats["max_concurrent_bank1_slots"]:
                    self.stats["max_concurrent_bank1_slots"] = len(surviving)
                for slot, req in surviving:
                    r = res_by_slot[slot]
                    self._b1_cache[slot].append(req.cur_tok)
                    self._b1_dirty[slot] = len(self._b1_cache[slot]) >= self.DISK_SAVE_MIN_POS
                    self._lru_tick += 1
                    self._b1_last_used[slot] = self._lru_tick

                    nt = int(r["next_token_id"])
                    req.cur_tok = nt
                    req.cur_pos += 1
                    req.emitted_count += 1
                    req.out_q.put(self._tok_ev_single(nt, r))

                    if nt == req.eos_id:
                        dec_ms = (now - req.t_dec0) * 1000.0
                        pending_done_events.append((req, ("DONE", "stop", req.emitted_count, dec_ms, 0)))
                        self._b1_active.pop(slot, None)
                        finished_slots_to_save.append(slot)
                    elif req.emitted_count >= req.max_tokens or req.cur_pos + 2 >= self.total_context:
                        dec_ms = (now - req.t_dec0) * 1000.0
                        pending_done_events.append((req, ("DONE", "length", req.emitted_count, dec_ms, 0)))
                        self._b1_active.pop(slot, None)
                        finished_slots_to_save.append(slot)
                    elif req.cancelled:
                        self._b1_active.pop(slot, None)
                        finished_slots_to_save.append(slot)

            for fs in finished_slots_to_save:
                self._on_b1_req_finished_worker_locked(fs)
            for req_d, ev_d in pending_done_events:
                req_d.out_q.put(ev_d)


class LiveGenTracker:
    """Thread-safe in-memory tracker + throttled JSON snapshot writer for `s0ma` Alt+L → 5 Live.

    Captures live `<think>`, visible output, tool calls, phase, and tok/s across both single-slot
    `/v1/chat/completions` and multi-slot `/v1/batch_completions` (RLVR rollouts), serving
    `GET /v1/live` and optionally writing `/tmp/s0ma-live-feed/inkd_<port>.json`.
    """

    MAX_RECENT = 32
    MAX_TEXT_CHARS = 64_000
    FLUSH_INTERVAL_S = 0.25

    def __init__(
        self,
        *,
        host: str,
        port: int,
        model_name: str,
        worker: WorkerClient,
        feed_dir: str = "",
    ) -> None:
        self.host = host
        self.port = int(port)
        self.model_name = model_name
        self.worker = worker
        self.feed_dir = (feed_dir or "").strip()
        self.snapshot_path: Optional[str] = (
            os.path.join(self.feed_dir, f"inkd_{self.port}.json") if self.feed_dir else None
        )
        self._lock = threading.Lock()
        self._active: Dict[str, Dict[str, Any]] = {}
        self._recent: List[Dict[str, Any]] = []
        self._last_flush_mono = 0.0
        if self.snapshot_path:
            try:
                os.makedirs(self.feed_dir, exist_ok=True)
                self._flush_snapshot(force=True)
            except OSError:
                pass

    @staticmethod
    def _clip_tail(s: str, limit: int = MAX_TEXT_CHARS) -> str:
        if len(s) <= limit:
            return s
        return "…(earlier output truncated)…\n" + s[-limit:]

    @staticmethod
    def _message_text(m: Any) -> str:
        if not isinstance(m, dict):
            return ""
        c = m.get("content")
        if isinstance(c, str):
            return c.strip()
        if isinstance(c, list):
            parts = []
            for part in c:
                if isinstance(part, str) and part.strip():
                    parts.append(part.strip())
                elif isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"].strip():
                    parts.append(part["text"].strip())
            return "\n".join(parts)
        return ""

    @staticmethod
    def _prompt_preview_from_messages(messages: Any) -> str:
        if not isinstance(messages, list):
            return ""
        for m in messages:
            if not isinstance(m, dict) or m.get("role") != "user":
                continue
            txt = " ".join(LiveGenTracker._message_text(m).split())
            if txt:
                return txt[:80]
        return ""

    @staticmethod
    def _initial_prompt_from_messages(messages: Any) -> str:
        if not isinstance(messages, list):
            return ""
        for m in messages:
            if isinstance(m, dict) and m.get("role") == "user":
                txt = LiveGenTracker._message_text(m)
                if txt:
                    return txt[:4000]
        return ""

    @staticmethod
    def _history_from_messages(messages: Any) -> Tuple[List[Dict[str, Any]], str]:
        """Extract compact prior turns (user message, assistant reasoning/content/tool_calls,
        and subsequent tool_results) plus any trailing pending user message for the current turn."""
        if not isinstance(messages, list) or not messages:
            return [], ""
        history: List[Dict[str, Any]] = []
        pending_user: List[str] = []
        i = 0
        n = len(messages)
        turn_idx = 0
        while i < n:
            m = messages[i]
            if not isinstance(m, dict):
                i += 1
                continue
            role = m.get("role")
            if role == "user":
                txt = LiveGenTracker._message_text(m)
                if txt:
                    pending_user.append(txt[:4000])
                i += 1
                continue
            if role != "assistant":
                i += 1
                continue
            turn_idx += 1
            user_msg = "\n\n".join(pending_user)[:4000] if pending_user else ""
            pending_user.clear()
            reasoning = str(m.get("reasoning_content") or m.get("reasoning") or "")
            content = LiveGenTracker._message_text(m)
            tcs_out: List[Dict[str, Any]] = []
            raw_tcs = m.get("tool_calls")
            if isinstance(raw_tcs, list):
                for tc in raw_tcs[:16]:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    name = str(fn.get("name") or "tool")
                    args = fn.get("arguments", "")
                    if not isinstance(args, str):
                        try:
                            args = json.dumps(args, ensure_ascii=False)
                        except Exception:
                            args = str(args)
                    tcs_out.append({"function": {"name": name, "arguments": args[:2000]}})
            trs_out: List[Dict[str, Any]] = []
            j = i + 1
            while j < n:
                nm = messages[j]
                if not isinstance(nm, dict) or nm.get("role") != "tool":
                    break
                tname = str(nm.get("name") or "tool")
                tout = LiveGenTracker._message_text(nm)
                is_err = tout.startswith("ERROR") or ("Traceback (most recent call last)" in tout)
                trs_out.append(
                    {
                        "name": tname,
                        "output": tout[:4000],
                        "exec_s": 0.0,
                        "is_error": is_err,
                    }
                )
                j += 1
            history.append(
                {
                    "turn": turn_idx,
                    "user_message": user_msg,
                    "reasoning": reasoning[-8000:] if len(reasoning) > 8000 else reasoning,
                    "content": content[-8000:] if len(content) > 8000 else content,
                    "tool_calls": tcs_out,
                    "tool_results": trs_out,
                }
            )
            i = j
        # Keep the most recent 40 turns to keep snapshot JSON fast & bounded.
        if len(history) > 40:
            history = history[-40:]
        tail_user = "\n\n".join(pending_user)[:4000] if pending_user else ""
        return history, tail_user

    @staticmethod
    def extract_meta(headers: Any, req_obj: Any, messages: Any = None) -> Dict[str, Any]:
        meta: Dict[str, Any] = {}
        if isinstance(req_obj, dict) and isinstance(req_obj.get("live_meta"), dict):
            meta.update(req_obj["live_meta"])
        if headers is not None:
            if not meta.get("conv_id"):
                cid = (
                    headers.get("X-S0ma-Conversation-Id")
                    or headers.get("X-Conversation-Id")
                    or (req_obj.get("conversation_id") if isinstance(req_obj, dict) else None)
                )
                if cid:
                    meta["conv_id"] = str(cid).strip()
            if not meta.get("run_label") and headers.get("X-S0ma-Run-Label"):
                meta["run_label"] = str(headers.get("X-S0ma-Run-Label")).strip()
            if not meta.get("task_id") and headers.get("X-S0ma-Task-Id"):
                meta["task_id"] = str(headers.get("X-S0ma-Task-Id")).strip()
            if meta.get("rollout_idx") is None and headers.get("X-S0ma-Rollout") not in (None, ""):
                try:
                    meta["rollout_idx"] = int(headers.get("X-S0ma-Rollout"))
                except ValueError:
                    pass
            if meta.get("turn") is None and headers.get("X-S0ma-Turn") not in (None, ""):
                try:
                    meta["turn"] = int(headers.get("X-S0ma-Turn"))
                except ValueError:
                    pass
        if not meta.get("prompt_preview"):
            prev = LiveGenTracker._prompt_preview_from_messages(messages)
            if prev:
                meta["prompt_preview"] = prev
        if not meta.get("prompt"):
            init_p = LiveGenTracker._initial_prompt_from_messages(messages)
            if init_p:
                meta["prompt"] = init_p
        if isinstance(messages, list) and messages:
            hist, tail_user = LiveGenTracker._history_from_messages(messages)
            if hist:
                meta["history"] = hist
                if meta.get("turn") is None:
                    meta["turn"] = len(hist) + 1
            if tail_user:
                meta["user_message"] = tail_user
        return meta

    def start(
        self,
        entry_id: str,
        *,
        slot: Optional[int] = None,
        prompt_toks: int = 0,
        effort: float = 0.0,
        temp: float = 0.0,
        meta: Optional[Dict[str, Any]] = None,
        phase: str = "queued",
    ) -> None:
        m = meta or {}
        now = time.time()
        mono = time.monotonic()
        rec: Dict[str, Any] = {
            "id": str(entry_id),
            "conv_id": str(m.get("conv_id") or ""),
            "slot": slot,
            "run_label": str(m.get("run_label") or ""),
            "task_id": str(m.get("task_id") or ""),
            "rollout_idx": m.get("rollout_idx"),
            "turn": int(m.get("turn") or 1),
            "prompt_preview": str(m.get("prompt_preview") or ""),
            "prompt": str(m.get("prompt") or ""),
            "user_message": str(m.get("user_message") or ""),
            "history": m.get("history") if isinstance(m.get("history"), list) else [],
            "phase": phase,
            "prompt_toks": int(prompt_toks),
            "cached_toks": 0,
            "gen_toks": 0,
            "tok_s": 0.0,
            "prefill_ms": 0.0,
            "elapsed_s": 0.0,
            "effort": float(effort),
            "temp": float(temp),
            "finish_reason": "",
            "error": "",
            "reasoning": "",
            "content": "",
            "_tc_by_idx": {},
            "tool_calls": [],
            "started_at": now,
            "updated_at": now,
            "_t0_mono": mono,
            "_t_dec_mono": 0.0,
        }
        with self._lock:
            self._active[entry_id] = rec
        self._flush_snapshot(force=True)

    def on_prefill(
        self,
        entry_id: str,
        prompt_toks: int,
        cached_toks: int,
        prefill_ms: float,
    ) -> None:
        now = time.time()
        mono = time.monotonic()
        with self._lock:
            rec = self._active.get(entry_id)
            if rec is None:
                return
            rec["prompt_toks"] = int(prompt_toks)
            rec["cached_toks"] = int(cached_toks)
            rec["prefill_ms"] = round(float(prefill_ms), 1)
            rec["phase"] = "thinking"
            rec["updated_at"] = now
            rec["elapsed_s"] = round(mono - rec["_t0_mono"], 2)
            rec["_t_dec_mono"] = mono
        self._flush_snapshot(force=False)

    def on_delta(
        self,
        entry_id: str,
        *,
        gen_toks: int,
        rd: str = "",
        cd: str = "",
        tcs: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        now = time.time()
        mono = time.monotonic()
        with self._lock:
            rec = self._active.get(entry_id)
            if rec is None:
                return
            rec["gen_toks"] = int(gen_toks)
            if rec["_t_dec_mono"] <= 0.0:
                rec["_t_dec_mono"] = mono
            dec_s = max(mono - rec["_t_dec_mono"], 0.05)
            rec["tok_s"] = round(rec["gen_toks"] / dec_s, 1)
            rec["elapsed_s"] = round(mono - rec["_t0_mono"], 2)
            rec["updated_at"] = now
            if rd:
                rec["reasoning"] = self._clip_tail(rec["reasoning"] + rd)
                rec["phase"] = "thinking"
            if cd:
                rec["content"] = self._clip_tail(rec["content"] + cd)
                rec["phase"] = "answering"
            if tcs:
                tc_map = rec["_tc_by_idx"]
                for tc_d in tcs:
                    idx = int(tc_d.get("index", len(tc_map)) or 0)
                    slot_tc = tc_map.setdefault(
                        idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                    if tc_d.get("id"):
                        slot_tc["id"] = str(tc_d["id"])
                    fn = tc_d.get("function") or {}
                    if fn.get("name"):
                        slot_tc["function"]["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot_tc["function"]["arguments"] = self._clip_tail(
                            slot_tc["function"]["arguments"] + str(fn["arguments"]), 8000
                        )
                rec["tool_calls"] = [tc_map[k] for k in sorted(tc_map)]
                rec["phase"] = "tool"
        self._flush_snapshot(force=False)

    def finish(
        self,
        entry_id: str,
        *,
        gen_toks: Optional[int] = None,
        tok_s: Optional[float] = None,
        finish_reason: str = "stop",
        error: str = "",
        reasoning: Optional[str] = None,
        content: Optional[str] = None,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        now = time.time()
        mono = time.monotonic()
        with self._lock:
            rec = self._active.pop(entry_id, None)
            if rec is None:
                return
            if gen_toks is not None:
                rec["gen_toks"] = int(gen_toks)
            if tok_s is not None and tok_s > 0.0:
                rec["tok_s"] = round(float(tok_s), 1)
            elif rec["_t_dec_mono"] > 0.0 and rec["gen_toks"] > 0:
                rec["tok_s"] = round(rec["gen_toks"] / max(mono - rec["_t_dec_mono"], 0.05), 1)
            rec["elapsed_s"] = round(mono - rec["_t0_mono"], 2)
            rec["finish_reason"] = str(finish_reason or "")
            rec["error"] = str(error or "")
            if reasoning is not None:
                rec["reasoning"] = self._clip_tail(reasoning)
            if content is not None:
                rec["content"] = self._clip_tail(content)
            if tool_calls is not None:
                rec["tool_calls"] = list(tool_calls)
            rec["phase"] = "error" if rec["error"] else "done"
            rec["updated_at"] = now
            pub = self._public_copy(rec)
            # Keep full `history` only on the newest finished turn of a conversation so
            # `_recent` snapshots stay compact instead of duplicating 40-turn histories 32x.
            if pub.get("history"):
                same_key = (pub.get("conv_id") or "", pub.get("task_id") or "", pub.get("rollout_idx"), pub.get("prompt_preview") or "")
                for older in self._recent:
                    older_key = (older.get("conv_id") or "", older.get("task_id") or "", older.get("rollout_idx"), older.get("prompt_preview") or "")
                    if older_key == same_key and older.get("history"):
                        older["history"] = []
            self._recent.insert(0, pub)
            if len(self._recent) > self.MAX_RECENT:
                del self._recent[self.MAX_RECENT :]
        self._flush_snapshot(force=True)

    @staticmethod
    def _public_copy(rec: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in rec.items() if not k.startswith("_")}

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            active_list = [self._public_copy(r) for r in self._active.values()]
            recent_list = list(self._recent)
        return {
            "schema": "s0ma.live.v1",
            "server": "inkd_v2",
            "pid": os.getpid(),
            "host": self.host,
            "port": self.port,
            "model": self.model_name,
            "adapter_path": str(getattr(self.worker, "adapter_path", "") or ""),
            "num_slots": int(getattr(self.worker, "num_slots", 1)),
            "max_context": int(getattr(self.worker, "max_context", 0)),
            "updated_at": time.time(),
            "active": active_list,
            "recent": recent_list,
        }

    def _flush_snapshot(self, *, force: bool = False) -> None:
        if not self.snapshot_path:
            return
        mono = time.monotonic()
        if not force and (mono - self._last_flush_mono) < self.FLUSH_INTERVAL_S:
            return
        self._last_flush_mono = mono
        try:
            snap = self.snapshot()
            data = json.dumps(snap, ensure_ascii=False).encode("utf-8")
            tmp = f"{self.snapshot_path}.tmp.{os.getpid()}"
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, self.snapshot_path)
        except OSError:
            pass

    def close(self) -> None:
        if self.snapshot_path:
            try:
                os.unlink(self.snapshot_path)
            except OSError:
                pass


def make_handler(
    codec: InklingChatCodec,
    worker: WorkerClient,
    model_name: str,
    default_effort: float,
    cot_log_path: str = "",
    continuous_batching: bool = False,
    cb_coalesce_ms: float = 2.0,
    cb_mixed_budget: int = 512,
    cb_shared_prefix_min: int = 256,
    dual_bank_concurrency: bool = False,
    full_chunk: int = 8192,
    bank_fg_steps: int = 2,
    bank_bg_steps: int = 1,
    bank_fg_prefill_chunk_busy: int = 2048,
    bank_bg_prefill_chunk: int = 2048,
    bank_bg_prefill_chunk_busy: int = 1024,
    bank_fg_steps_per_bg_pf: int = 4,
    vision_encoder: Optional[InklingVisionEncoder] = None,
    default_temperature: float = 0.0,
    default_top_p: float = 0.95,
    live_tracker: Optional[LiveGenTracker] = None,
    elastic_bank1_max_slots: int = 0,
    elastic_bank1_total_context: int = 524288,
    elastic_bank1_init_ring: int = 8192,
    elastic_bank1_idle_reclaim_s: float = 60.0,
    elastic_bank1_kv_dir: str = "",
    elastic_bank1_kv_max_gib: float = 12.0,
):
    cot_lock = threading.Lock()
    scheduler: Optional[ContinuousBatchScheduler] = (
        ContinuousBatchScheduler(
            worker,
            coalesce_ms=cb_coalesce_ms,
            mixed_budget=cb_mixed_budget,
            shared_prefix_min=cb_shared_prefix_min,
        )
        if (continuous_batching and getattr(worker, "num_slots", 1) > 1)
        else None
    )
    eff_eb1_slots = (
        int(elastic_bank1_max_slots)
        if int(elastic_bank1_max_slots) > 0
        else int(getattr(worker, "elastic_bank1_max_slots", 0))
    )
    eff_eb1_total = (
        int(elastic_bank1_total_context)
        if int(elastic_bank1_max_slots) > 0
        else (int(getattr(worker, "elastic_bank1_total_context", 0)) or int(elastic_bank1_total_context))
    )
    eff_eb1_init = (
        int(elastic_bank1_init_ring)
        if int(elastic_bank1_max_slots) > 0
        else (int(getattr(worker, "elastic_bank1_init_ring", 0)) or int(elastic_bank1_init_ring))
    )
    dual_bank: Optional[Any] = None
    if scheduler is None and getattr(worker, "num_slots", 1) == 1 and eff_eb1_slots > 0:
        dual_bank = ElasticDualBankScheduler(
            worker,
            max_slots=eff_eb1_slots,
            total_context=eff_eb1_total,
            init_ring=eff_eb1_init,
            idle_reclaim_s=elastic_bank1_idle_reclaim_s,
            full_chunk=full_chunk,
            fg_steps=bank_fg_steps,
            bg_steps=bank_bg_steps,
            fg_prefill_chunk_busy=bank_fg_prefill_chunk_busy,
            fg_steps_per_bg_pf=bank_fg_steps_per_bg_pf,
            coalesce_ms=cb_coalesce_ms,
            mixed_budget=cb_mixed_budget,
            shared_prefix_min=cb_shared_prefix_min,
            disk_kv_dir=elastic_bank1_kv_dir,
            disk_kv_max_gib=elastic_bank1_kv_max_gib,
        )
    elif (
        scheduler is None
        and dual_bank_concurrency
        and getattr(worker, "num_slots", 1) == 1
        and int(getattr(worker, "scratch_context", 0)) > 0
    ):
        dual_bank = DualBankScheduler(
            worker,
            full_chunk=full_chunk,
            fg_steps=bank_fg_steps,
            bg_steps=bank_bg_steps,
            fg_prefill_chunk_busy=bank_fg_prefill_chunk_busy,
            bg_prefill_chunk=bank_bg_prefill_chunk,
            bg_prefill_chunk_busy=bank_bg_prefill_chunk_busy,
            fg_steps_per_bg_pf=bank_fg_steps_per_bg_pf,
        )

    @contextmanager
    def _exclusive(invalidate_all: bool = False, drain_active: bool = True) -> Iterator[None]:
        if scheduler is not None:
            with scheduler.exclusive_session(invalidate_all=invalidate_all):
                yield
        elif dual_bank is not None:
            with dual_bank.exclusive_session(drain_active=drain_active):
                yield
        else:
            yield

    cot_file_handle: List[Any] = [None]

    def _cot_write(text: str) -> None:
        if not cot_log_path or not text:
            return
        try:
            with cot_lock:
                fh = cot_file_handle[0]
                if fh is None or fh.closed:
                    fh = open(cot_log_path, "a", encoding="utf-8")
                    cot_file_handle[0] = fh
                fh.write(text)
                fh.flush()
        except OSError:
            try:
                if cot_file_handle[0] is not None:
                    cot_file_handle[0].close()
            except OSError:
                pass
            cot_file_handle[0] = None

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True
        cb_scheduler = scheduler
        dual_bank_scheduler = dual_bank
        live = live_tracker

        def log_message(self, fmt: str, *args: Any) -> None:
            pass  # keep stderr clean

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            if code >= 400:
                sys.stderr.write(f"[inkd-http] {self.command} {self.path} -> {code} {str(obj)[:240]}\n")
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path_clean = self.path.split("?", 1)[0].rstrip("/")
            if path_clean in ("/live", "/v1/live"):
                if live_tracker is not None:
                    self._send_json(200, live_tracker.snapshot())
                else:
                    self._send_json(200, {"schema": "s0ma.live.v1", "active": [], "recent": []})
                return
            if path_clean in ("/steer", "/v1/steer", "/internal/steer", "/v1/internal/steer"):
                self._send_json(200, {"status": "ok", **worker.steer_state})
                return
            if path_clean in ("/health", "/v1/health"):
                health_obj: Dict[str, Any] = {
                    "status": "ok",
                    "model": model_name,
                    "max_context": worker.max_context,
                    "hard_max_context": int(getattr(worker, "hard_max_context", 1048576)),
                    "context_expansions": int(getattr(worker, "context_expansions", 0)),
                    "context_expansion_events": list(getattr(worker, "context_expansion_events", [])),
                    "scratch_context": int(getattr(worker, "scratch_context", 0)),
                    "num_slots": worker.num_slots,
                    "adapter_path": worker.adapter_path,
                    "adapter_rank": worker.adapter_rank,
                    "steer": worker.steer_state,
                    "continuous_batching": scheduler is not None,
                    "dual_bank_concurrency": dual_bank is not None,
                    "vision": {
                        "enabled": vision_encoder is not None,
                        "loaded": vision_encoder.is_loaded if vision_encoder is not None else False,
                        "device": vision_encoder.device if vision_encoder is not None else None,
                    },
                }
                if scheduler is not None:
                    health_obj["scheduler"] = scheduler.snapshot_stats()
                if dual_bank is not None:
                    health_obj["dual_bank"] = dual_bank.snapshot_stats()
                    if isinstance(dual_bank, ElasticDualBankScheduler):
                        health_obj["elastic_bank1"] = dual_bank.snapshot_elastic_stats()
                self._send_json(200, health_obj)
                return
            if path_clean in ("/version", "/v1/version"):
                self._send_json(200, {"version": "inkd_v2", "server": "inkd_v2", "model": model_name})
                return
            if path_clean in ("/v1/conversations", "/conversations"):
                self._send_json(200, {"conversations": []})
                return
            if path_clean == "/metrics":
                if isinstance(dual_bank, ElasticDualBankScheduler):
                    b0_ctx = int(getattr(worker, "kv_init_context", 0))
                    if b0_ctx <= 0 or b0_ctx > int(worker.max_context):
                        b0_ctx = int(worker.max_context)
                    kv_pool = b0_ctx + int(dual_bank.total_context)
                else:
                    kv_pool = int(worker.max_context) * int(worker.num_slots) + int(getattr(worker, "scratch_context", 0))
                n_running = 0
                n_waiting = 0
                in_use_tok = 0
                max_seq_tok = 0
                if dual_bank is not None:
                    db_st = dual_bank.snapshot_stats()
                    n_running = int(db_st["active_banks"])
                    n_waiting = int(db_st["pending_requests"])
                    in_use_tok = int(db_st["in_use_tokens"])
                    max_seq_tok = int(db_st["max_seq_tokens"])
                elif scheduler is not None:
                    cb_st = scheduler.snapshot_stats()
                    n_running = int(cb_st["active_slots"])
                    n_waiting = int(cb_st["pending_requests"])
                kv_free = max(0, kv_pool - in_use_tok)
                lab = '{model_name="%s"}' % model_name.replace("\\", "\\\\").replace('"', '\\"')
                lines = [
                    "# TYPE vllm:num_requests_running gauge",
                    f"vllm:num_requests_running{lab} {n_running}",
                    "# TYPE vllm:num_requests_waiting gauge",
                    f"vllm:num_requests_waiting{lab} {n_waiting}",
                    "# TYPE fne:kv_pool_tokens gauge",
                    f"fne:kv_pool_tokens{lab} {kv_pool}",
                    "# TYPE fne:kv_free_tokens gauge",
                    f"fne:kv_free_tokens{lab} {kv_free}",
                    "# TYPE fne:kv_tokens_per_sequence gauge",
                    f"fne:kv_tokens_per_sequence{lab} {max_seq_tok}",
                ]
                body = ("\n".join(lines) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                return
            if path_clean in ("/v1/models", "/models"):
                if isinstance(dual_bank, ElasticDualBankScheduler):
                    b0_ctx = int(getattr(worker, "kv_init_context", 0))
                    if b0_ctx <= 0 or b0_ctx > int(worker.max_context):
                        b0_ctx = int(worker.max_context)
                    kv_pool = b0_ctx + int(dual_bank.total_context)
                else:
                    kv_pool = int(worker.max_context) * int(worker.num_slots) + int(getattr(worker, "scratch_context", 0))
                in_use_tok = 0
                max_seq_tok = 0
                if dual_bank is not None:
                    db_st = dual_bank.snapshot_stats()
                    in_use_tok = int(db_st["in_use_tokens"])
                    max_seq_tok = int(db_st["max_seq_tokens"])
                kv_free = max(0, kv_pool - in_use_tok)
                ds41_feats = ["priority", "conversation_id", "conversation_end", "prefill_progress"]
                model_entry: Dict[str, Any] = {
                    "id": model_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "inkd",
                    "root": model_name,
                    "parent": None,
                    "permission": [],
                    "max_model_len": int(worker.max_context),
                    "kv_pool_tokens": kv_pool,
                    "kv_free_tokens": kv_free,
                    "kv_tokens_per_sequence": max_seq_tok,
                    "ds41_features": ds41_feats,
                }
                models_resp: Dict[str, Any] = {
                    "object": "list",
                    "kv_pool_tokens": kv_pool,
                    "kv_free_tokens": kv_free,
                    "ds41_features": ds41_feats,
                    "data": [model_entry],
                }
                if isinstance(dual_bank, ElasticDualBankScheduler):
                    model_entry["worker_lanes"] = int(dual_bank.max_slots)
                    models_resp["worker_lanes"] = int(dual_bank.max_slots)
                self._send_json(200, models_resp)
                return
            self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})

        def do_POST(self) -> None:
            path_clean = self.path.split("?", 1)[0].rstrip("/")
            if path_clean in ("/tokenize", "/v1/tokenize"):
                try:
                    clen = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(clen).decode("utf-8")) if clen > 0 else {}
                    if not isinstance(req, dict):
                        raise ValueError("request body must be a JSON object")
                    img_spans_tok: List[ImageSpan] = []
                    if "messages" in req:
                        effort = resolve_effort(req.get("reasoning_effort"), default_effort, req.get("chat_template_kwargs"))
                        toks, img_spans_tok = codec.render_multimodal_prompt(
                            req.get("messages") or [],
                            tools=req.get("tools"),
                            reasoning_effort=effort,
                            vision_encoder=vision_encoder,
                        )
                    elif isinstance(req.get("prompt"), str):
                        add = bool(req.get("add_special_tokens", True))
                        toks = list(codec.tok.encode(req["prompt"], add_special_tokens=add).ids)
                    else:
                        raise ValueError("prompt or messages is required")
                    out_tok: Dict[str, Any] = {
                        "count": len(toks),
                        "max_model_len": int(worker.max_context),
                        "tokens": toks,
                    }
                    if img_spans_tok:
                        out_tok["num_images"] = len(img_spans_tok)
                        out_tok["image_tokens"] = sum(s.num_tokens for s in img_spans_tok)
                    if req.get("return_token_strs"):
                        out_tok["token_strs"] = [codec.tok.decode([t], skip_special_tokens=False) for t in toks]
                    self._send_json(200, out_tok)
                except Exception as e:
                    self._send_json(400, {"object": "error", "message": str(e), "type": "BadRequestError", "param": None, "code": 400})
                return
            if path_clean in ("/detokenize", "/v1/detokenize"):
                try:
                    clen = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(clen).decode("utf-8")) if clen > 0 else {}
                    ids = req.get("tokens") if isinstance(req, dict) else None
                    if not isinstance(ids, list):
                        raise ValueError("tokens must be a list of ints")
                    self._send_json(200, {"prompt": codec.tok.decode([int(i) for i in ids], skip_special_tokens=False)})
                except Exception as e:
                    self._send_json(400, {"object": "error", "message": str(e), "type": "BadRequestError", "param": None, "code": 400})
                return
            if path_clean in ("/v1/conversations/end", "/conversations/end"):
                try:
                    clen = int(self.headers.get("Content-Length", "0"))
                    if clen > 0:
                        self.rfile.read(clen)
                except Exception:
                    pass
                shrink_res: Optional[Dict[str, Any]] = None
                try:
                    if dual_bank is not None:
                        shrink_res = dual_bank.try_shrink_bank1()
                    else:
                        shrink_fn = getattr(worker, "try_shrink_kv_if_idle", None)
                        if callable(shrink_fn):
                            if scheduler is None:
                                shrink_res = shrink_fn()
                            else:
                                st = scheduler.snapshot_stats()
                                if st.get("active_slots", 0) == 0 and st.get("pending_requests", 0) == 0:
                                    with _exclusive(invalidate_all=False):
                                        shrink_res = shrink_fn()
                except Exception as e:
                    sys.stderr.write(f"[inkd-server] SHRINK_KV on /conversations/end skipped: {e}\n")
                resp: Dict[str, Any] = {
                    "ok": True,
                    "dropped_ram": 0,
                    "dropped_disk": 0,
                    "dropped_queued": 0,
                    "idle_slots": 0,
                    "bytes": 0,
                }
                if isinstance(shrink_res, dict):
                    resp["kv_shrunk"] = bool(shrink_res.get("shrunk", False))
                    resp["global_ring"] = int(shrink_res.get("global_ring", worker.max_context))
                    resp["vram_experts"] = int(shrink_res.get("vram_experts", 0))
                self._send_json(200, resp)
                return
            if path_clean in ("/internal/vram/evict", "/v1/internal/vram/evict"):
                try:
                    clen = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(clen) if clen > 0 else b"{}"
                    req = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                except Exception as e:
                    self._send_json(400, {"error": {"message": f"Invalid JSON: {e}"}})
                    return
                if "bytes" in req:
                    target_b = int(req["bytes"])
                else:
                    target_b = int(float(req.get("gib", 2.4)) * (1024.0 ** 3))
                try:
                    with _exclusive(invalidate_all=False, drain_active=False):
                        res = worker.evict_vram(target_b)
                    self._send_json(200, res)
                except Exception as e:
                    self._send_json(500, {"error": {"message": f"VRAM evict failed: {e}"}})
                return

            if path_clean in ("/internal/elastic/reclaim", "/v1/internal/elastic/reclaim"):
                try:
                    if isinstance(dual_bank, ElasticDualBankScheduler):
                        res = dual_bank.force_reclaim_bank1() or {"shrunk": False, "busy": True}
                        self._send_json(200, {"ok": True, **res})
                    else:
                        self._send_json(200, {"ok": False, "reason": "elastic_bank1_disabled"})
                except Exception as e:
                    self._send_json(500, {"error": {"message": f"Elastic Bank-1 reclaim failed: {e}"}})
                return

            if path_clean in ("/internal/vram/reclaim", "/v1/internal/vram/reclaim"):
                try:
                    with _exclusive(invalidate_all=False, drain_active=False):
                        res = worker.reclaim_vram()
                    self._send_json(200, res)
                except Exception as e:
                    self._send_json(500, {"error": {"message": f"VRAM reclaim failed: {e}"}})
                return

            if path_clean in ("/internal/vram/promote", "/v1/internal/vram/promote"):
                try:
                    clen = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(clen) if clen > 0 else b"{}"
                    req = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                except Exception as e:
                    self._send_json(400, {"error": {"message": f"Invalid JSON: {e}"}})
                    return
                if "bytes" in req:
                    budget_b = int(req["bytes"])
                elif "gib" in req:
                    budget_b = int(float(req["gib"]) * (1024.0 ** 3))
                else:
                    budget_b = 0
                try:
                    with _exclusive(invalidate_all=False, drain_active=False):
                        res = worker.promote_vram(budget_b)
                    self._send_json(200, res)
                except Exception as e:
                    self._send_json(500, {"error": {"message": f"VRAM promote failed: {e}"}})
                return

            if path_clean in ("/internal/mtp_draft_temp_scale", "/v1/internal/mtp_draft_temp_scale"):
                try:
                    clen = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(clen) if clen > 0 else b"{}"
                    req = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                    scale = float(req.get("scale", 0.0))
                    with _exclusive(invalidate_all=False, drain_active=False):
                        res = worker.set_mtp_draft_temp_scale(scale)
                    self._send_json(200, res)
                except Exception as e:
                    self._send_json(500, {"error": {"message": f"set_mtp_draft_temp_scale failed: {e}"}})
                return

            if path_clean in ("/steer", "/v1/steer", "/internal/steer", "/v1/internal/steer"):
                try:
                    clen = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(clen) if clen > 0 else b"{}"
                    req = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                    scale = float(req.get("scale", worker.steer_state.get("scale", 0.0)))
                    l0 = int(req["l0"]) if "l0" in req and req["l0"] is not None else None
                    l1 = int(req["l1"]) if "l1" in req and req["l1"] is not None else None
                    mode = int(req["mode"]) if "mode" in req and req["mode"] is not None else None
                    with _exclusive(invalidate_all=True):
                        res = worker.set_steer(scale, l0=l0, l1=l1, mode=mode)
                    self._send_json(200, res)
                except Exception as e:
                    self._send_json(500, {"error": {"message": f"set_steer failed: {e}"}})
                return

            if path_clean in ("/internal/kv/save", "/v1/internal/kv/save"):
                try:
                    clen = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(clen) if clen > 0 else b"{}"
                    req = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                    dst_path = str(req.get("path", "") or "").strip()
                    with _exclusive(invalidate_all=False, drain_active=False):
                        res = worker.save_kv_cache(dst_path)
                    self._send_json(200, res)
                except Exception as e:
                    self._send_json(500, {"error": {"message": f"save_kv_cache failed: {e}"}})
                return

            if path_clean in ("/v1/reload_adapter", "/reload_adapter"):
                try:
                    clen = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(clen) if clen > 0 else b"{}"
                    req = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                except Exception as e:
                    self._send_json(400, {"error": {"message": f"Invalid JSON: {e}"}})
                    return
                raw_path = req.get("adapter_path")
                if raw_path is None:
                    raw_path = req.get("path")
                if raw_path is None:
                    raw_path = req.get("adapter", "")
                adapter_path = "" if raw_path is None else str(raw_path).strip()
                try:
                    with _exclusive(invalidate_all=True):
                        res = worker.reload_adapter(adapter_path)
                        if hasattr(dual_bank, "on_adapter_reloaded"):
                            dual_bank.on_adapter_reloaded()
                    _cot_write(f"\n[RELOAD_ADAPTER] path={adapter_path or 'stock'} rank={res['rank']} ({res['reload_ms']:.1f}ms)\n")
                    self._send_json(200, res)
                except Exception as e:
                    self._send_json(400, {"error": {"message": f"Adapter reload failed: {e}"}})
                return

            if path_clean in ("/v1/slots/prefill", "/slots/prefill"):
                try:
                    clen = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(clen).decode("utf-8"))
                    slot = int(req.get("slot", 0))
                    append = bool(req.get("append", False))
                    temperature = float(req.get("temperature", 0.0) if req.get("temperature") is not None else 0.0)
                    top_p = float(req.get("top_p", 1.0) if req.get("top_p") is not None else 1.0)
                    seed = int(req.get("seed") if req.get("seed") is not None else 42)
                    if "token_ids" in req and req["token_ids"] is not None:
                        tids = [int(x) for x in req["token_ids"]]
                    else:
                        effort = resolve_effort(
                req.get("reasoning_effort"),
                default_effort,
                req.get("chat_template_kwargs"),
            )
                        tids = codec.render_prompt_ids(req.get("messages") or [], tools=req.get("tools"), reasoning_effort=effort)
                    with _exclusive(invalidate_all=True):
                        res = worker.prefill_slot(slot, tids, append=append, temperature=temperature, top_p=top_p, seed=seed)
                    if bool(req.get("return_token_ids", False)):
                        res["prompt_token_ids"] = tids
                    self._send_json(200, res)
                except Exception as e:
                    self._send_json(400, {"error": {"message": f"Slot prefill failed: {e}"}})
                return

            if path_clean in ("/v1/slots/fork", "/slots/fork"):
                try:
                    clen = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(clen).decode("utf-8"))
                    src_slot = int(req.get("src_slot", 0))
                    dst_slots = [int(x) for x in (req.get("dst_slots") or [])]
                    if not dst_slots:
                        raise ValueError("dst_slots must be a non-empty list of ints")
                    with _exclusive(invalidate_all=True):
                        res = worker.fork_slot(src_slot, dst_slots)
                    self._send_json(200, res)
                except Exception as e:
                    self._send_json(400, {"error": {"message": f"Slot fork failed: {e}"}})
                return

            if path_clean in ("/v1/slots/step", "/slots/step"):
                try:
                    clen = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(clen).decode("utf-8"))
                    items = req.get("items") or []
                    if not items:
                        raise ValueError("items must be a non-empty list")
                    with _exclusive(invalidate_all=True):
                        res = worker.step_batch(items)
                    self._send_json(200, {"results": res})
                except Exception as e:
                    self._send_json(400, {"error": {"message": f"Slot step_batch failed: {e}"}})
                return

            if path_clean in ("/v1/slots/free", "/slots/free"):
                try:
                    clen = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(clen).decode("utf-8"))
                    slot = int(req.get("slot", 0))
                    with _exclusive(invalidate_all=True):
                        res = worker.free_slot(slot)
                    self._send_json(200, res)
                except Exception as e:
                    self._send_json(400, {"error": {"message": f"Slot free failed: {e}"}})
                return

            if path_clean in ("/v1/batch_completions", "/batch_completions", "/v1/rl_rollout_batch", "/rl_rollout_batch"):
                try:
                    clen = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(clen).decode("utf-8"))
                except Exception as e:
                    self._send_json(400, {"error": {"message": f"Invalid JSON: {e}"}})
                    return

                req_id = uuid.uuid4().hex[:10]
                batch_id = f"batchcmpl-{req_id}"
                created = int(time.time())
                return_token_ids = bool(req.get("return_token_ids", True))
                return_logprobs = bool(req.get("return_logprobs", True))
                parse_messages = bool(req.get("parse_messages", True))

                def _build_choice(
                    idx: int,
                    slot_id: int,
                    tids: List[int],
                    lps: List[float],
                    raw_fr: str,
                    loop_actions: Optional[List[int]] = None,
                    p_loop_trace: Optional[List[float]] = None,
                ) -> Dict[str, Any]:
                    choice: Dict[str, Any] = {"index": idx, "slot": slot_id}
                    if parse_messages:
                        p = IncrementalResponseParser(codec, f"{req_id}_{idx}")
                        p.feed(tids)
                        p.finish()
                        final_fr = "tool_calls" if (p.tool_calls and raw_fr == "stop") else raw_fr
                        msg: Dict[str, Any] = {
                            "role": "assistant",
                            "content": "".join(p.content_parts),
                        }
                        r_str = "".join(p.reasoning_parts)
                        if r_str:
                            msg["reasoning_content"] = r_str
                        if p.tool_calls:
                            msg["tool_calls"] = p.tool_calls
                        choice["message"] = msg
                        choice["finish_reason"] = final_fr
                    else:
                        choice["finish_reason"] = raw_fr
                    if return_token_ids:
                        choice["token_ids"] = tids
                    if return_logprobs:
                        choice["logprobs"] = lps
                    if loop_actions:
                        n_t2 = sum(1 for a in loop_actions if a != 0)
                        choice["loop_actions"] = loop_actions
                        choice["p_loop_trace"] = p_loop_trace if p_loop_trace is not None else []
                        choice["n_t1"] = len(loop_actions) - n_t2
                        choice["n_t2"] = n_t2
                    return choice

                # Mode B: Grouped heterogeneous requests list (1..worker.num_slots independent prompts)
                grouped_reqs = req.get("requests") or req.get("prompts")
                if grouped_reqs is not None:
                    try:
                        if not isinstance(grouped_reqs, list) or len(grouped_reqs) == 0:
                            raise ValueError("requests must be a non-empty list")
                        K = len(grouped_reqs)
                        if K > worker.num_slots:
                            raise ValueError(f"requests count ({K}) exceeds worker num_slots ({worker.num_slots})")
                        default_max = int(req.get("max_tokens") or req.get("max_completion_tokens") or 2048)
                        default_temp = float(req.get("temperature", 0.7) if req.get("temperature") is not None else 0.7)
                        default_topp = float(req.get("top_p", 0.95) if req.get("top_p") is not None else 0.95)
                        base_seed = int(req.get("seed") if req.get("seed") is not None else (int(time.time() * 1000) & 0x7FFFFFFF))

                        slot_prompts: List[List[int]] = []
                        slot_max: List[int] = []
                        slot_temp: List[float] = []
                        slot_topp: List[float] = []
                        slot_seed: List[int] = []
                        slot_eff: List[float] = []
                        slot_meta: List[Dict[str, Any]] = []
                        for b, item in enumerate(grouped_reqs):
                            eff = resolve_effort(item.get("reasoning_effort"), default_effort)
                            if "prompt_token_ids" in item and item["prompt_token_ids"] is not None:
                                pids = [int(x) for x in item["prompt_token_ids"]]
                            else:
                                pids = codec.render_prompt_ids(item.get("messages") or [], tools=item.get("tools"), reasoning_effort=eff)
                            slot_prompts.append(pids)
                            slot_max.append(int(item.get("max_tokens") or item.get("max_completion_tokens") or default_max))
                            slot_temp.append(float(item.get("temperature", default_temp) if item.get("temperature") is not None else default_temp))
                            slot_topp.append(float(item.get("top_p", default_topp) if item.get("top_p") is not None else default_topp))
                            slot_seed.append(int(item.get("seed") if item.get("seed") is not None else (base_seed + b)))
                            slot_eff.append(float(eff))
                            slot_meta.append(LiveGenTracker.extract_meta(self.headers, item, item.get("messages")))

                        emitted_ids: List[List[int]] = [[] for _ in range(K)]
                        emitted_lps: List[List[float]] = [[] for _ in range(K)]
                        emitted_loop_actions: List[List[int]] = [[] for _ in range(K)]
                        emitted_p_loops: List[List[float]] = [[] for _ in range(K)]
                        reasons: List[str] = ["length"] * K
                        done: List[bool] = [False] * K
                        cur_tok: List[int] = [0] * K
                        cur_pos: List[int] = [0] * K
                        total_pf_ms = 0.0
                        total_fork_ms = 0.0
                        total_cached_toks = 0
                        phys_slot: List[int] = [-1] * K
                        live_ids: List[str] = [f"{batch_id}_b{b}" for b in range(K)]
                        live_parsers: List[Optional[IncrementalResponseParser]] = [
                            IncrementalResponseParser(codec, f"lv_{req_id}_{b}") if live_tracker is not None else None
                            for b in range(K)
                        ]
                        live_pending_toks: List[List[int]] = [[] for _ in range(K)]
                        live_started = False
                        batch_err_msg = ""

                        try:
                            with _exclusive(invalidate_all=True):
                                with worker.lock:
                                    if not hasattr(worker, "_batch_slot_cache"):
                                        worker._batch_slot_cache = [[] for _ in range(worker.num_slots)]
                                    # Step 1: Greedy longest exact strict prefix match against persistent Mode-B slot cache
                                    req_cached_len: List[int] = [0] * K
                                    cands: List[Tuple[int, int, int]] = []
                                    for b in range(K):
                                        p_b = slot_prompts[b]
                                        len_p = len(p_b)
                                        for s in range(worker.num_slots):
                                            c_s = worker._batch_slot_cache[s]
                                            lc = len(c_s)
                                            if 0 < lc < len_p and p_b[:lc] == c_s:
                                                cands.append((lc, b, s))
                                    cands.sort(key=lambda x: x[0], reverse=True)
                                    used_reqs: set = set()
                                    used_slots: set = set()
                                    for lc, b, s in cands:
                                        if b in used_reqs or s in used_slots:
                                            continue
                                        used_reqs.add(b)
                                        used_slots.add(s)
                                        phys_slot[b] = s
                                        req_cached_len[b] = lc
                                        total_cached_toks += lc

                                    free_slots = [s for s in range(worker.num_slots) if s not in used_slots]
                                    for b in range(K):
                                        if b not in used_reqs:
                                            s = free_slots.pop(0)
                                            used_slots.add(s)
                                            phys_slot[b] = s
                                            req_cached_len[b] = 0

                                    if live_tracker is not None:
                                        for b in range(K):
                                            live_tracker.start(
                                                live_ids[b],
                                                slot=phys_slot[b],
                                                prompt_toks=len(slot_prompts[b]),
                                                effort=slot_eff[b],
                                                temp=slot_temp[b],
                                                meta=slot_meta[b],
                                                phase="prefill",
                                            )
                                        live_started = True

                                    # Clear cache entries for slots we are about to mutate (defensive on error)
                                    for b in range(K):
                                        worker._batch_slot_cache[phys_slot[b]] = []

                                    for b in range(K):
                                        need_pf = len(slot_prompts[b]) + 256
                                        if need_pf >= worker.max_context:
                                            worker.maybe_expand_max_context(len(slot_prompts[b]) + 4096, reason="batch_prefill")

                                    slot_to_req: Dict[int, int] = {phys_slot[b]: b for b in range(K)}

                                    # Step 2: Deduplicate identical cold prompts via 1-sweep PREFILL_FORK (or FORK_SLOT fallback)
                                    cold_groups: Dict[Tuple[int, ...], List[int]] = {}
                                    for b in range(K):
                                        if req_cached_len[b] == 0:
                                            cold_groups.setdefault(tuple(slot_prompts[b]), []).append(b)

                                    prefill_fork_groups: List[List[int]] = []
                                    phase1_cold_items: List[Dict[str, Any]] = []
                                    phase1_final_reqs: set = set()
                                    fork_ops: List[Tuple[int, List[int]]] = []
                                    phase2_append_items: List[Dict[str, Any]] = []

                                    for _key, grp in cold_groups.items():
                                        p_len = len(slot_prompts[grp[0]])
                                        if len(grp) >= 2 and p_len >= 16 and hasattr(worker, "_prefill_fork_unlocked"):
                                            prefill_fork_groups.append(grp)
                                        elif len(grp) >= 2 and p_len >= 2 and hasattr(worker, "_fork_slot_unlocked"):
                                            lead_b = grp[0]
                                            lead_s = phys_slot[lead_b]
                                            sib_slots = [phys_slot[r] for r in grp[1:]]
                                            phase1_cold_items.append({
                                                "slot": lead_s,
                                                "append": False,
                                                "temperature": slot_temp[lead_b],
                                                "top_p": slot_topp[lead_b],
                                                "seed": slot_seed[lead_b],
                                                "token_ids": slot_prompts[lead_b][:-1],
                                            })
                                            fork_ops.append((lead_s, sib_slots))
                                            for r in grp:
                                                phase2_append_items.append({
                                                    "slot": phys_slot[r],
                                                    "append": True,
                                                    "temperature": slot_temp[r],
                                                    "top_p": slot_topp[r],
                                                    "seed": slot_seed[r],
                                                    "token_ids": [slot_prompts[r][-1]],
                                                })
                                        else:
                                            for r in grp:
                                                phase1_cold_items.append({
                                                    "slot": phys_slot[r],
                                                    "append": False,
                                                    "temperature": slot_temp[r],
                                                    "top_p": slot_topp[r],
                                                    "seed": slot_seed[r],
                                                    "token_ids": slot_prompts[r],
                                                })
                                                phase1_final_reqs.add(r)

                                    for b in range(K):
                                        if req_cached_len[b] > 0:
                                            phase2_append_items.append({
                                                "slot": phys_slot[b],
                                                "append": True,
                                                "temperature": slot_temp[b],
                                                "top_p": slot_topp[b],
                                                "seed": slot_seed[b],
                                                "token_ids": slot_prompts[b][req_cached_len[b]:],
                                            })

                                    final_pf: Dict[int, Dict[str, Any]] = {}

                                    def _run_pf_phase(items_list: List[Dict[str, Any]], capture_reqs: Optional[set]) -> None:
                                        nonlocal total_pf_ms
                                        if not items_list:
                                            return
                                        if len(items_list) > 1 and hasattr(worker, "_prefill_multi_unlocked"):
                                            pf_ms_p, pf_res_p = worker._prefill_multi_unlocked(items_list)
                                            total_pf_ms += pf_ms_p
                                            for pf_r in pf_res_p:
                                                r_idx = slot_to_req[int(pf_r["slot"])]
                                                if capture_reqs is None or r_idx in capture_reqs:
                                                    final_pf[r_idx] = pf_r
                                        else:
                                            for it in items_list:
                                                pf_r = worker._prefill_slot_unlocked(
                                                    int(it["slot"]), it["token_ids"], append=bool(it["append"]),
                                                    temperature=float(it["temperature"]), top_p=float(it["top_p"]),
                                                    seed=int(it["seed"]),
                                                )
                                                total_pf_ms += pf_r["prefill_ms"]
                                                r_idx = slot_to_req[int(pf_r["slot"])]
                                                if capture_reqs is None or r_idx in capture_reqs:
                                                    final_pf[r_idx] = pf_r

                                    # Phase 0: 1-sweep PREFILL_FORK for identical cold prompt groups
                                    for grp in prefill_fork_groups:
                                        lead_b = grp[0]
                                        lead_s = phys_slot[lead_b]
                                        targets = [
                                            {
                                                "slot": phys_slot[r],
                                                "temperature": slot_temp[r],
                                                "top_p": slot_topp[r],
                                                "seed": slot_seed[r],
                                            }
                                            for r in grp
                                        ]
                                        pf_ms_g, fk_ms_g, pf_res_g = worker._prefill_fork_unlocked(
                                            lead_s, slot_prompts[lead_b], targets,
                                        )
                                        total_pf_ms += pf_ms_g
                                        total_fork_ms += fk_ms_g
                                        for pf_r in pf_res_g:
                                            final_pf[slot_to_req[int(pf_r["slot"])]] = pf_r
                                    # Phase 1: Cold unique prompts / prefixes (C++ PREFILL_MULTI also dedups partial shared prefixes >=256!)
                                    _run_pf_phase(phase1_cold_items, phase1_final_reqs)
                                    # Phase 2: GPU-to-GPU FORK_SLOT for fallback shared cold prefixes
                                    for lead_s, sib_slots in fork_ops:
                                        fk = worker._fork_slot_unlocked(lead_s, sib_slots)
                                        total_fork_ms += float(fk.get("fork_ms", 0.0))
                                    # Phase 3: Append deltas (prefix hits + final token of fallback forked cold groups)
                                    _run_pf_phase(phase2_append_items, None)

                                    for b in range(K):
                                        pf = final_pf[b]
                                        cur_pos[b] = pf["pos"]
                                        ft = pf["first_token_id"]
                                        flp = pf["logprob"]
                                        emitted_ids[b].append(ft)
                                        emitted_lps[b].append(flp)
                                        if "loop_action" in pf:
                                            emitted_loop_actions[b].append(int(pf["loop_action"]))
                                            emitted_p_loops[b].append(float(pf.get("p_loop", 0.0)))
                                        cur_tok[b] = ft
                                        if ft == codec.eos_id:
                                            done[b] = True
                                            reasons[b] = "stop"
                                        elif slot_max[b] <= 1:
                                            done[b] = True
                                            reasons[b] = "length"
                                        if live_tracker is not None:
                                            live_tracker.on_prefill(live_ids[b], len(slot_prompts[b]), req_cached_len[b], total_pf_ms / max(K, 1))
                                            live_pending_toks[b].append(ft)

                                    t_dec0 = time.monotonic()
                                    live_step_i = 0
                                    use_step_n = hasattr(worker, "_step_batch_n_unlocked")
                                    n_batch_steps = 6 if (live_tracker is not None) else 8
                                    while True:
                                        step_items = []
                                        for b in range(K):
                                            if done[b]:
                                                continue
                                            if cur_pos[b] + 256 >= worker.max_context and cur_pos[b] + 256 < worker.hard_max_context:
                                                worker.maybe_expand_max_context(cur_pos[b] + 4096, reason="batch_decode")
                                            rem_emit = min(slot_max[b] - len(emitted_ids[b]), worker.max_context - cur_pos[b] - 2)
                                            if rem_emit <= 0:
                                                done[b] = True
                                                reasons[b] = "length"
                                                continue
                                            step_items.append({
                                                "slot": phys_slot[b],
                                                "token_id": cur_tok[b],
                                                "temperature": slot_temp[b],
                                                "top_p": slot_topp[b],
                                                "seed": slot_seed[b],
                                                "max_emit": rem_emit,
                                            })
                                        if not step_items:
                                            break
                                        if use_step_n:
                                            step_res = worker._step_batch_n_unlocked(
                                                step_items, max_steps=n_batch_steps, eos_id=codec.eos_id,
                                            )
                                            for r in step_res:
                                                b = slot_to_req[r["slot"]]
                                                toks_r = r["token_ids"]
                                                lps_r = r["logprobs"]
                                                if not toks_r:
                                                    continue
                                                emitted_ids[b].extend(toks_r)
                                                emitted_lps[b].extend(lps_r)
                                                if "loop_actions" in r:
                                                    emitted_loop_actions[b].extend(r["loop_actions"])
                                                    emitted_p_loops[b].extend(r.get("p_loops", []))
                                                cur_tok[b] = toks_r[-1]
                                                cur_pos[b] += len(toks_r)
                                                if live_tracker is not None:
                                                    live_pending_toks[b].extend(toks_r)
                                                if cur_pos[b] + 256 >= worker.max_context and cur_pos[b] + 256 < worker.hard_max_context:
                                                    worker.maybe_expand_max_context(cur_pos[b] + 4096, reason="batch_decode_step")
                                                if toks_r[-1] == codec.eos_id:
                                                    done[b] = True
                                                    reasons[b] = "stop"
                                                elif len(emitted_ids[b]) >= slot_max[b] or cur_pos[b] + 2 >= worker.max_context:
                                                    done[b] = True
                                                    reasons[b] = "length"
                                            live_step_i += n_batch_steps
                                        else:
                                            step_res = worker._step_batch_unlocked(step_items)
                                            for r in step_res:
                                                b = slot_to_req[r["slot"]]
                                                nt = r["next_token_id"]
                                                lp = r["logprob"]
                                                emitted_ids[b].append(nt)
                                                emitted_lps[b].append(lp)
                                                if "loop_action" in r:
                                                    emitted_loop_actions[b].append(int(r["loop_action"]))
                                                    emitted_p_loops[b].append(float(r.get("p_loop", 0.0)))
                                                cur_tok[b] = nt
                                                cur_pos[b] += 1
                                                if live_tracker is not None:
                                                    live_pending_toks[b].append(nt)
                                                if nt == codec.eos_id:
                                                    done[b] = True
                                                    reasons[b] = "stop"
                                                elif len(emitted_ids[b]) >= slot_max[b]:
                                                    done[b] = True
                                                    reasons[b] = "length"
                                            live_step_i += 1
                                        if live_tracker is not None and (use_step_n or (live_step_i % 6 == 0)):
                                            for b in range(K):
                                                ptoks = live_pending_toks[b]
                                                if ptoks and live_parsers[b] is not None:
                                                    rd_b, cd_b, tcs_b = live_parsers[b].feed(ptoks)
                                                    ptoks.clear()
                                                    live_tracker.on_delta(
                                                        live_ids[b],
                                                        gen_toks=len(emitted_ids[b]),
                                                        rd=rd_b,
                                                        cd=cd_b,
                                                        tcs=tcs_b,
                                                    )
                                    dec_ms = (time.monotonic() - t_dec0) * 1000.0

                                    # Commit exact ingested token prefix per physical slot for next turn's Mode-B cache hit
                                    for b in range(K):
                                        ingested = slot_prompts[b] + emitted_ids[b][:-1]
                                        if len(ingested) == cur_pos[b]:
                                            worker._batch_slot_cache[phys_slot[b]] = ingested
                                        else:
                                            worker._batch_slot_cache[phys_slot[b]] = []
                        except Exception as e:
                            batch_err_msg = str(e)
                            raise
                        finally:
                            if live_tracker is not None and live_started:
                                for b in range(K):
                                    lp_b = live_parsers[b]
                                    if lp_b is not None:
                                        if live_pending_toks[b]:
                                            rd_b, cd_b, tcs_b = lp_b.feed(live_pending_toks[b])
                                            live_pending_toks[b].clear()
                                            live_tracker.on_delta(live_ids[b], gen_toks=len(emitted_ids[b]), rd=rd_b, cd=cd_b, tcs=tcs_b)
                                        rd_f, cd_f, tcs_f = lp_b.finish()
                                        if rd_f or cd_f or tcs_f:
                                            live_tracker.on_delta(live_ids[b], gen_toks=len(emitted_ids[b]), rd=rd_f, cd=cd_f, tcs=tcs_f)
                                    live_tracker.finish(
                                        live_ids[b],
                                        gen_toks=len(emitted_ids[b]),
                                        finish_reason=reasons[b],
                                        error=batch_err_msg,
                                    )

                        choices = [
                            _build_choice(
                                b,
                                phys_slot[b],
                                emitted_ids[b],
                                emitted_lps[b],
                                reasons[b],
                                loop_actions=emitted_loop_actions[b] or None,
                                p_loop_trace=emitted_p_loops[b] or None,
                            )
                            for b in range(K)
                        ]
                        total_prompt_toks = sum(len(p) for p in slot_prompts)
                        total_comp_toks = sum(len(x) for x in emitted_ids)
                        agg_tps = total_comp_toks / max(dec_ms / 1000.0, 1e-6)
                        payload: Dict[str, Any] = {
                            "id": batch_id,
                            "object": "batch.completion",
                            "created": created,
                            "model": model_name,
                            "choices": choices,
                            "usage": {
                                "prompt_tokens": total_prompt_toks,
                                "completion_tokens": total_comp_toks,
                                "total_tokens": total_prompt_toks + total_comp_toks,
                                "prompt_tokens_details": {"cached_tokens": total_cached_toks},
                            },
                            "inkd_timing": {
                                "prefill_ms": total_pf_ms,
                                "fork_ms": total_fork_ms,
                                "decode_ms": dec_ms,
                                "agg_tok_s": agg_tps,
                                "cached_prompt_tokens": total_cached_toks,
                                "num_slots": worker.num_slots,
                                "max_context": worker.max_context,
                                "context_expansions": int(getattr(worker, "context_expansions", 0)),
                            },
                        }
                        if return_token_ids:
                            payload["prompt_token_ids_list"] = slot_prompts
                        self._send_json(200, payload)
                    except Exception as e:
                        self._send_json(400, {"error": {"message": f"Batch completions (grouped) failed: {e}"}})
                    return

                # Mode A: Shared-prefix G-way rollout using FORK_SLOT + GEN_BATCH
                try:
                    G = int(req.get("n") or req.get("G") or min(4, worker.num_slots))
                    if G < 1 or G > worker.num_slots:
                        raise ValueError(f"n/G ({G}) must be in 1..{worker.num_slots}")
                    max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 2048)
                    temperature = float(req.get("temperature", 0.7) if req.get("temperature") is not None else 0.7)
                    top_p = float(req.get("top_p", 0.95) if req.get("top_p") is not None else 0.95)
                    raw_seeds = req.get("seeds")
                    if isinstance(raw_seeds, list) and raw_seeds:
                        seeds = [int(x) for x in raw_seeds]
                        base_sd = seeds[0]
                    else:
                        base_sd = int(req.get("seed") if req.get("seed") is not None else (int(time.time() * 1000) & 0x7FFFFFFF))
                        seeds = [base_sd + b for b in range(G)]
                    while len(seeds) < G:
                        seeds.append(base_sd + len(seeds))
                    seeds = seeds[:G]

                    effort_a = resolve_effort(
                        req.get("reasoning_effort"),
                        default_effort,
                        req.get("chat_template_kwargs"),
                    )
                    if "prompt_token_ids" in req and req["prompt_token_ids"] is not None:
                        prompt_ids = [int(x) for x in req["prompt_token_ids"]]
                    else:
                        prompt_ids = codec.render_prompt_ids(req.get("messages") or [], tools=req.get("tools"), reasoning_effort=effort_a)

                    live_a_ids: List[str] = [f"{batch_id}_g{idx}" for idx in range(G)]
                    if live_tracker is not None:
                        raw_meta_list = req.get("live_meta_list")
                        base_meta_a = LiveGenTracker.extract_meta(self.headers, req, req.get("messages"))
                        for idx in range(G):
                            m_i = dict(base_meta_a)
                            if isinstance(raw_meta_list, list) and idx < len(raw_meta_list) and isinstance(raw_meta_list[idx], dict):
                                m_i.update(raw_meta_list[idx])
                            if m_i.get("rollout_idx") is None:
                                m_i["rollout_idx"] = idx
                            live_tracker.start(
                                live_a_ids[idx],
                                slot=idx,
                                prompt_toks=len(prompt_ids),
                                effort=float(effort_a),
                                temp=temperature,
                                meta=m_i,
                                phase="thinking",
                            )
                    try:
                        with _exclusive(invalidate_all=True):
                            res = worker.generate_batch(prompt_ids, G, max_tokens, codec.eos_id, temperature, top_p, seeds)
                    except Exception as e_a:
                        if live_tracker is not None:
                            for idx in range(G):
                                live_tracker.finish(live_a_ids[idx], error=str(e_a))
                        raise
                    choices = [
                        _build_choice(idx, sl["slot"], sl["token_ids"], sl["logprobs"], sl["finish_reason"])
                        for idx, sl in enumerate(res["slots"])
                    ]
                    if live_tracker is not None:
                        per_slot_tps = float(res.get("agg_tok_s", 0.0) or 0.0) / max(G, 1)
                        for idx, ch in enumerate(choices):
                            msg_c = ch.get("message") or {}
                            live_tracker.finish(
                                live_a_ids[idx],
                                gen_toks=len(res["slots"][idx]["token_ids"]),
                                tok_s=per_slot_tps,
                                finish_reason=str(ch.get("finish_reason") or "stop"),
                                reasoning=str(msg_c.get("reasoning_content") or ""),
                                content=str(msg_c.get("content") or ""),
                                tool_calls=msg_c.get("tool_calls") or [],
                            )
                    total_comp = sum(len(sl["token_ids"]) for sl in res["slots"])
                    payload = {
                        "id": batch_id,
                        "object": "batch.completion",
                        "created": created,
                        "model": model_name,
                        "choices": choices,
                        "usage": {
                            "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": total_comp,
                            "total_tokens": res["prompt_tokens"] + total_comp,
                        },
                        "inkd_timing": {
                            "prefill_ms": res["prefill_ms"],
                            "fork_ms": res["fork_ms"],
                            "decode_ms": res["decode_ms"],
                            "agg_tok_s": res["agg_tok_s"],
                            "ms_per_step": res["ms_per_step"],
                            "vram_hit_pct": res["vram_hit_pct"],
                            "avg_cold_misses_per_layer": res["avg_cold_misses_per_layer"],
                            "avg_active_slots": res["avg_active_slots"],
                            "cached_prompt_tokens": res.get("cached_prompt_tokens", 0),
                            "delta_prompt_tokens": res.get("delta_prompt_tokens", res["prompt_tokens"]),
                            "num_slots": worker.num_slots,
                        },
                    }
                    if return_token_ids:
                        payload["prompt_token_ids"] = prompt_ids
                    self._send_json(200, payload)
                except Exception as e:
                    self._send_json(400, {"error": {"message": f"Batch completions failed: {e}"}})
                return

            if path_clean not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})
                return
            t_http_start = time.monotonic()
            try:
                clen = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(clen)
                req = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {e}"}})
                return

            messages = req.get("messages") or []
            tools = req.get("tools")
            stream = bool(req.get("stream", False))
            max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 8192)
            temperature = float(req.get("temperature", default_temperature) if req.get("temperature") is not None else default_temperature)
            top_p = float(req.get("top_p", default_top_p) if req.get("top_p") is not None else default_top_p)
            seed = int(req.get("seed") or (int(time.time() * 1000) & 0x7FFFFFFF))
            effort = resolve_effort(
                req.get("reasoning_effort"),
                default_effort,
                req.get("chat_template_kwargs"),
            )
            rl_rollout = bool(req.get("rl_rollout", False))
            stochastic_halt = bool(req.get("stochastic_halt", rl_rollout))
            # Dedicated multi-slot ContinuousBatchScheduler uses 100% lossless exact-logprob Batched Suffix Copy-Draft
            # (`STEP_BATCH_SPEC`), so allow spec by default there; keep spec disabled by default on DualBank Bank-1 (MTP).
            default_disable_spec = rl_rollout if (dual_bank is not None) else False
            disable_spec = bool(req.get("disable_spec", default_disable_spec))
            want_lp_single = bool(req.get("logprobs", False)) or bool(req.get("return_logprobs", False)) or rl_rollout
            want_depth_tel = bool(req.get("return_depth_telemetry", False)) or rl_rollout
            return_token_ids = bool(req.get("return_token_ids", False)) or rl_rollout
            req_strip_old = req.get("strip_old_thinking")
            if req_strip_old is None and rl_rollout:
                req_strip_old = False
            req_trim_loop = req.get("trim_loop_thinking")
            if req_trim_loop is None and rl_rollout:
                req_trim_loop = False

            image_spans: List[ImageSpan] = []
            try:
                if "prompt_token_ids" in req and req["prompt_token_ids"] is not None:
                    prompt_ids = [int(x) for x in req["prompt_token_ids"]]
                else:
                    prompt_ids, image_spans = codec.render_multimodal_prompt(
                        messages,
                        tools=tools,
                        reasoning_effort=effort,
                        vision_encoder=vision_encoder,
                        strip_old_thinking=req_strip_old,
                        trim_loop_thinking=req_trim_loop,
                    )
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Template/vision render error: {e}"}})
                return
            fe_ms = (time.monotonic() - t_http_start) * 1000.0

            raw_prio = req.get("priority")
            conv_id = str(req.get("conversation_id") or "").strip()
            if isinstance(raw_prio, (int, float)) and not isinstance(raw_prio, bool):
                req_priority = int(raw_prio)
            elif rl_rollout:
                req_priority = 20
            elif len(tools or []) > 0 or len(prompt_ids) > 65536 or effort >= 0.65:
                req_priority = 0
            elif len(tools or []) == 0 and len(prompt_ids) <= 65536 and effort <= 0.35:
                req_priority = 20
            else:
                req_priority = 10

            # Bank routing hint: 0 = foreground main session (Bank 0), 1 = background side-call (Bank 1), -1 = auto
            cid_low = conv_id.lower()
            if cid_low.startswith("sleep:") or req_priority > 5:
                bank_pref = 1
            elif cid_low.startswith("main:") or cid_low.startswith("job:") or (
                req_priority == 0 and (len(tools or []) > 0 or len(prompt_ids) >= 32768)
            ):
                bank_pref = 0
            else:
                bank_pref = -1

            target_bank_db = (
                dual_bank.choose_bank(
                    req_priority, conv_id, len(tools or []), len(prompt_ids),
                    has_images=bool(image_spans),
                )
                if dual_bank is not None
                else (0 if bank_pref == 0 else 1)
            )
            log_live_cot = (dual_bank is None) or (target_bank_db == 0)

            # Pin user-turn boundary checkpoints (no assistant message after the last user message) so
            # long agentic tool-calling loops (5..500 calls) NEVER evict the --strip-old-thinking rollback point!
            # Skip post-prompt pinning when image_spans are present: the worker pins the pre-image prefix
            # boundary instead so releasing transient screenshots hits `[ckpt]` instead of a full 0->N miss.
            _last_u = -1
            for _mi, _m in enumerate(messages):
                if isinstance(_m, dict) and _m.get("role") == "user":
                    _last_u = _mi
            pin_ckpt = bool(
                _last_u >= 0
                and not image_spans
                and not any(isinstance(_m, dict) and _m.get("role") == "assistant" for _m in messages[_last_u + 1 :])
            )

            stream_opts = req.get("stream_options") if isinstance(req.get("stream_options"), dict) else {}
            include_prefill_progress = bool(stream_opts.get("include_prefill_progress", False))
            img_log_suffix = ""
            if image_spans:
                tot_itok = sum(s.num_tokens for s in image_spans)
                tot_ims = sum(s.encode_ms for s in image_spans)
                n_hits = sum(1 for s in image_spans if s.cache_hit)
                img_log_suffix = f" imgs={len(image_spans)}({tot_itok}tok,{tot_ims:.0f}ms,hit={n_hits}/{len(image_spans)})"
            if scheduler is None or image_spans:
                bank_tag = f" bank=b{target_bank_db}" if dual_bank is not None else ""
                cid_tag = f" cid={conv_id[:32]}" if conv_id else ""
                sys.stderr.write(
                    f"[inkd-http] POST {path_clean} model={req.get('model')} prompt_toks={len(prompt_ids)} "
                    f"max_tok={max_tokens} stream={int(stream)} prog={int(include_prefill_progress)} "
                    f"effort={effort:.2f} temp={temperature:.2f} top_p={top_p:.2f} tools={len(tools or [])} "
                    f"prio={req_priority}{bank_tag}{cid_tag} fe={fe_ms:.1f}ms{img_log_suffix}\n"
                )

            req_id = uuid.uuid4().hex[:10]
            chat_id = f"chatcmpl-{req_id}"
            created = int(time.time())
            parser = IncrementalResponseParser(codec, req_id)
            timing_info: Dict[str, float] = {"lock_wait_ms": 0.0, "ttft_vis_ms": -1.0}
            req_live_meta = LiveGenTracker.extract_meta(self.headers, req, messages) if live_tracker is not None else {}

            def _iter_single_stream(emit_queued_cb=None):
                if dual_bank is not None:
                    yield from dual_bank.submit_stream(
                        bank=target_bank_db,
                        priority=req_priority,
                        prompt_ids=prompt_ids,
                        max_tokens=max_tokens,
                        eos_id=codec.eos_id,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed,
                        image_spans=image_spans,
                        pin_ckpt=pin_ckpt,
                        emit_queued_cb=emit_queued_cb,
                        timing_info=timing_info,
                        stochastic_halt=stochastic_halt,
                        disable_spec=disable_spec,
                    )
                elif scheduler is not None and not image_spans:
                    yield from scheduler.submit_stream(
                        prompt_ids, max_tokens, codec.eos_id, temperature, top_p, seed,
                        stochastic_halt=stochastic_halt, disable_spec=disable_spec,
                    )
                elif scheduler is not None and image_spans:
                    t_lw0 = time.monotonic()
                    with _exclusive(invalidate_all=True):
                        with worker.lock.prioritized(req_priority):
                            timing_info["lock_wait_ms"] = (time.monotonic() - t_lw0) * 1000.0
                            yield from worker.generate_stream(
                                prompt_ids, max_tokens, codec.eos_id, temperature, top_p, seed,
                                image_spans=image_spans, bank_pref=bank_pref, pin_ckpt=pin_ckpt,
                                rl_rollout=rl_rollout,
                            )
                else:
                    t_lw0 = time.monotonic()
                    if emit_queued_cb is not None:
                        wait_slice = 0.15
                        acquired = worker.lock.acquire(timeout=wait_slice, priority=req_priority)
                        while not acquired:
                            if not emit_queued_cb():
                                return
                            acquired = worker.lock.acquire(timeout=0.25, priority=req_priority)
                        timing_info["lock_wait_ms"] = (time.monotonic() - t_lw0) * 1000.0
                        try:
                            yield from worker.generate_stream(
                                prompt_ids, max_tokens, codec.eos_id, temperature, top_p, seed,
                                image_spans=image_spans, bank_pref=bank_pref, pin_ckpt=pin_ckpt,
                                rl_rollout=rl_rollout,
                            )
                        finally:
                            worker.lock.release()
                    else:
                        with worker.lock.prioritized(req_priority):
                            timing_info["lock_wait_ms"] = (time.monotonic() - t_lw0) * 1000.0
                            yield from worker.generate_stream(
                                prompt_ids, max_tokens, codec.eos_id, temperature, top_p, seed,
                                image_spans=image_spans, bank_pref=bank_pref, pin_ckpt=pin_ckpt,
                                rl_rollout=rl_rollout,
                            )

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()

                def send_sse(obj: Dict[str, Any]) -> bool:
                    try:
                        payload = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(payload)
                        self.wfile.flush()
                        return True
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return False

                def _emit_queued() -> bool:
                    return send_sse({
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [],
                        "prefill_progress": {
                            "processed_tokens": 0,
                            "total_tokens": len(prompt_ids),
                            "phase": "queued",
                        },
                    })

                prompt_toks = len(prompt_ids)
                comp_toks = 0
                cached_prompt_toks = 0
                prefill_ms = 0.0
                decode_ms = 0.0
                emitted_token_ids: List[int] = []
                finish_reason = "stop"
                err_msg: Optional[str] = None
                cur_sec = ""
                if live_tracker is not None:
                    live_tracker.start(
                        chat_id,
                        slot=target_bank_db if dual_bank is not None else 0,
                        prompt_toks=prompt_toks,
                        effort=effort,
                        temp=temperature,
                        meta=req_live_meta,
                        phase="queued",
                    )

                try:
                    for ev in _iter_single_stream(emit_queued_cb=_emit_queued if include_prefill_progress else None):
                        kind = ev[0]
                        if kind == "PREFILL_PROG":
                            if include_prefill_progress:
                                _, proc_t, tot_t, cache_t, cache_src, tps_v, eta_v = ev
                                pp_obj: Dict[str, Any] = {
                                    "processed_tokens": proc_t,
                                    "total_tokens": tot_t,
                                    "cached_tokens": cache_t,
                                    "cache_source": cache_src,
                                    "phase": "prefill",
                                }
                                if tps_v > 0.0:
                                    pp_obj["tokens_per_sec"] = round(tps_v, 1)
                                if eta_v >= 0:
                                    pp_obj["eta_ms"] = eta_v
                                if not send_sse({
                                    "id": chat_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [],
                                    "prefill_progress": pp_obj,
                                }):
                                    break
                            continue
                        if kind == "ERR":
                            err_msg = str(ev[1])
                            _cot_write(f"\n[ERR] {err_msg}\n")
                            send_sse({"error": {"message": err_msg}})
                            break
                        if kind == "PREFILL":
                            prompt_toks = ev[1]
                            hit_toks = ev[2]
                            pf_ms = ev[3]
                            cached_prompt_toks = hit_toks
                            prefill_ms = pf_ms
                            if live_tracker is not None:
                                live_tracker.on_prefill(chat_id, prompt_toks, hit_toks, pf_ms)
                            if log_live_cot:
                                _cot_write(
                                    f"\n{'='*72}\n"
                                    f"[TURN {time.strftime('%H:%M:%S')}] model={model_name} effort={effort} "
                                    f"prompt={prompt_toks} (hit={hit_toks}, {pf_ms:.0f}ms)\n"
                                    f"{'='*72}\n"
                                )
                            if not send_sse({
                                "id": chat_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                            }):
                                break
                        elif kind == "TOK":
                            tids = ev[1]
                            if return_token_ids:
                                emitted_token_ids.extend(tids)
                            comp_toks += len(tids)
                            rd, cd, tcs = parser.feed(tids)
                            if live_tracker is not None:
                                live_tracker.on_delta(chat_id, gen_toks=comp_toks, rd=rd, cd=cd, tcs=tcs)
                            delta: Dict[str, Any] = {}
                            if rd:
                                delta["reasoning_content"] = rd
                                if log_live_cot:
                                    if cur_sec != "think":
                                        _cot_write("\n[THINK]\n")
                                        cur_sec = "think"
                                    _cot_write(rd)
                            if cd:
                                delta["content"] = cd
                                if log_live_cot:
                                    if cur_sec != "text":
                                        _cot_write("\n\n[CONTENT]\n")
                                        cur_sec = "text"
                                    _cot_write(cd)
                            if tcs:
                                delta["tool_calls"] = tcs
                                if log_live_cot:
                                    for tc in tcs:
                                        fn = tc.get("function") or {}
                                        if fn.get("name"):
                                            _cot_write(f"\n\n[TOOL CALL] {fn.get('name')} ")
                                        if fn.get("arguments"):
                                            _cot_write(fn.get("arguments"))
                                    cur_sec = "tool"
                            if delta:
                                if timing_info["ttft_vis_ms"] < 0.0:
                                    timing_info["ttft_vis_ms"] = (time.monotonic() - t_http_start) * 1000.0
                                if not send_sse({
                                    "id": chat_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                }):
                                    break
                        elif kind == "DONE":
                            finish_reason = ev[1]
                            comp_toks = ev[2]
                            dec_ms = ev[3]
                            decode_ms = dec_ms
                            rd, cd, tcs = parser.finish()
                            if live_tracker is not None and (rd or cd or tcs):
                                live_tracker.on_delta(chat_id, gen_toks=comp_toks, rd=rd, cd=cd, tcs=tcs)
                            delta = {}
                            if rd:
                                delta["reasoning_content"] = rd
                                if log_live_cot:
                                    _cot_write(rd)
                            if cd:
                                delta["content"] = cd
                                if log_live_cot:
                                    _cot_write(cd)
                            if tcs:
                                delta["tool_calls"] = tcs
                                if log_live_cot:
                                    for tc in tcs:
                                        fn = tc.get("function") or {}
                                        if fn.get("name"):
                                            _cot_write(f"\n\n[TOOL CALL] {fn.get('name')} ")
                                        if fn.get("arguments"):
                                            _cot_write(fn.get("arguments"))
                            tps = comp_toks / max(dec_ms / 1000.0, 1e-6)
                            if log_live_cot:
                                _cot_write(f"\n[DONE] gen={comp_toks} tok in {dec_ms/1000.0:.1f}s ({tps:.1f} tok/s, reason={finish_reason})\n")
                            else:
                                _cot_write(
                                    f"\n[b{target_bank_db} DONE] prompt={prompt_toks} (hit={cached_prompt_toks}, {prefill_ms:.0f}ms) "
                                    f"gen={comp_toks} tok in {dec_ms/1000.0:.1f}s ({tps:.1f} tok/s, reason={finish_reason})\n"
                                )
                            if delta:
                                if timing_info["ttft_vis_ms"] < 0.0:
                                    timing_info["ttft_vis_ms"] = (time.monotonic() - t_http_start) * 1000.0
                                send_sse({
                                    "id": chat_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                })
                            sys.stderr.write(
                                f"[inkd-http] DONE prompt={prompt_toks} hit={cached_prompt_toks} prio={req_priority} "
                                f"fe={fe_ms:.1f}ms qwait={timing_info['lock_wait_ms']:.1f}ms "
                                f"pf={prefill_ms:.1f}ms ttft_vis={timing_info['ttft_vis_ms']:.1f}ms\n"
                            )
                            final_fr = "tool_calls" if (parser.tool_calls and finish_reason == "stop") else finish_reason
                            final_chunk: Dict[str, Any] = {
                                "id": chat_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": final_fr}],
                                "usage": {
                                    "prompt_tokens": prompt_toks,
                                    "completion_tokens": comp_toks,
                                    "total_tokens": prompt_toks + comp_toks,
                                    "prompt_tokens_details": {"cached_tokens": cached_prompt_toks},
                                },
                            }
                            if return_token_ids:
                                final_chunk["prompt_token_ids"] = prompt_ids
                                final_chunk["completion_token_ids"] = emitted_token_ids
                                final_chunk["inkd_timing"] = {
                                    "prefill_ms": prefill_ms,
                                    "decode_ms": decode_ms,
                                    "cached_prompt_tokens": cached_prompt_toks,
                                }
                            send_sse(final_chunk)
                            try:
                                self.wfile.write(b"data: [DONE]\n\n")
                                self.wfile.flush()
                            except OSError:
                                pass
                            break
                finally:
                    if live_tracker is not None:
                        fin_tps = (comp_toks / max(decode_ms / 1000.0, 1e-6)) if decode_ms > 0.0 else None
                        fin_fr = "tool_calls" if (parser.tool_calls and finish_reason == "stop") else finish_reason
                        live_tracker.finish(
                            chat_id,
                            gen_toks=comp_toks,
                            tok_s=fin_tps,
                            finish_reason=fin_fr,
                            error=err_msg or "",
                        )
                return

            # Non-streaming JSON response (transparent Option A+ FORK_SLOT + GEN_BATCH when n > 1!)
            n_choices = int(req.get("n") or 1)
            if n_choices > 1:
                if n_choices > worker.num_slots:
                    self._send_json(
                        400,
                        {"error": {"message": f"Requested n={n_choices} exceeds worker --num-slots={worker.num_slots}"}},
                    )
                    return
                try:
                    raw_seeds = req.get("seeds")
                    if isinstance(raw_seeds, list) and raw_seeds:
                        seeds = [int(x) for x in raw_seeds]
                    else:
                        seeds = [seed + b for b in range(n_choices)]
                    while len(seeds) < n_choices:
                        seeds.append(seed + len(seeds))
                    seeds = seeds[:n_choices]
                    with _exclusive(invalidate_all=True):
                        res = worker.generate_batch(
                            prompt_ids, n_choices, max_tokens, codec.eos_id, temperature, top_p, seeds,
                            image_spans=image_spans,
                        )
                    want_lp = bool(req.get("logprobs", False)) or bool(req.get("return_logprobs", False))
                    choices_out: List[Dict[str, Any]] = []
                    total_comp = 0
                    for idx, sl in enumerate(res["slots"]):
                        p_sl = IncrementalResponseParser(codec, f"{req_id}_{idx}")
                        p_sl.feed(sl["token_ids"])
                        p_sl.finish()
                        raw_fr = sl["finish_reason"]
                        final_fr = "tool_calls" if (p_sl.tool_calls and raw_fr == "stop") else raw_fr
                        msg_sl: Dict[str, Any] = {
                            "role": "assistant",
                            "content": "".join(p_sl.content_parts),
                        }
                        r_str = "".join(p_sl.reasoning_parts)
                        if r_str:
                            msg_sl["reasoning_content"] = r_str
                        if p_sl.tool_calls:
                            msg_sl["tool_calls"] = p_sl.tool_calls
                        ch_obj: Dict[str, Any] = {"index": idx, "message": msg_sl, "finish_reason": final_fr}
                        if return_token_ids:
                            ch_obj["token_ids"] = sl["token_ids"]
                        if want_lp:
                            ch_obj["logprobs"] = sl["logprobs"]
                        choices_out.append(ch_obj)
                        total_comp += len(sl["token_ids"])
                    resp_payload: Dict[str, Any] = {
                        "id": chat_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": choices_out,
                        "usage": {
                            "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": total_comp,
                            "total_tokens": res["prompt_tokens"] + total_comp,
                        },
                    }
                    if return_token_ids or want_lp:
                        resp_payload["prompt_token_ids"] = prompt_ids
                        resp_payload["inkd_timing"] = {
                            "prefill_ms": res["prefill_ms"],
                            "fork_ms": res["fork_ms"],
                            "decode_ms": res["decode_ms"],
                            "agg_tok_s": res["agg_tok_s"],
                            "ms_per_step": res["ms_per_step"],
                            "vram_hit_pct": res["vram_hit_pct"],
                            "avg_cold_misses_per_layer": res["avg_cold_misses_per_layer"],
                            "avg_active_slots": res["avg_active_slots"],
                            "cached_prompt_tokens": res.get("cached_prompt_tokens", 0),
                            "delta_prompt_tokens": res.get("delta_prompt_tokens", res["prompt_tokens"]),
                        }
                    self._send_json(200, resp_payload)
                except Exception as e:
                    self._send_json(400, {"error": {"message": f"Batched chat completion failed: {e}"}})
                return

            if len(prompt_ids) + 256 >= worker.max_context:
                try:
                    worker.maybe_expand_max_context(len(prompt_ids) + 4096, reason="chat_prefill")
                except Exception as ex_c:
                    self._send_json(400, {"error": {"message": str(ex_c)}})
                    return

            # Use HTTP/1.1 Transfer-Encoding: chunked with periodic RFC-8259 leading-space
            # keepalives so transparent proxies (e.g. Harbor/gost) never drop long reasoning turns.
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.flush()

            write_lock = threading.Lock()
            hb_stop = threading.Event()
            hb_failed = False

            def _send_chunk(data: bytes) -> None:
                if not data:
                    return
                self.wfile.write(f"{len(data):x}\r\n".encode("ascii"))
                self.wfile.write(data)
                self.wfile.write(b"\r\n")
                self.wfile.flush()

            def _heartbeat() -> None:
                nonlocal hb_failed
                while not hb_stop.wait(5.0):
                    with write_lock:
                        if hb_stop.is_set():
                            break
                        try:
                            _send_chunk(b" ")
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            hb_failed = True
                            break

            hb_thread = threading.Thread(target=_heartbeat, daemon=True)
            hb_thread.start()

            prompt_toks = len(prompt_ids)
            comp_toks = 0
            cached_prompt_toks = 0
            prefill_ms = 0.0
            decode_ms = 0.0
            emitted_token_ids = []
            emitted_logprobs: List[float] = []
            emitted_p_loops: List[float] = []
            emitted_loop_actions: List[int] = []
            finish_reason = "stop"
            stream_err: Optional[str] = None
            if live_tracker is not None:
                live_tracker.start(
                    chat_id,
                    slot=target_bank_db if dual_bank is not None else 0,
                    prompt_toks=prompt_toks,
                    effort=effort,
                    temp=temperature,
                    meta=req_live_meta,
                    phase="queued",
                )
            try:
                for ev in _iter_single_stream():
                    if hb_failed:
                        break
                    kind = ev[0]
                    if kind == "ERR":
                        stream_err = str(ev[1])
                        break
                    if kind == "PREFILL":
                        prompt_toks = ev[1]
                        cached_prompt_toks = ev[2]
                        prefill_ms = ev[3]
                        if live_tracker is not None:
                            live_tracker.on_prefill(chat_id, prompt_toks, cached_prompt_toks, prefill_ms)
                    elif kind == "TOK":
                        if return_token_ids:
                            emitted_token_ids.extend(ev[1])
                        if (want_lp_single or want_depth_tel) and len(ev) >= 5:
                            if ev[2]:
                                emitted_logprobs.extend(ev[2])
                            if ev[3]:
                                emitted_p_loops.extend(ev[3])
                            if ev[4]:
                                emitted_loop_actions.extend(ev[4])
                        rd_ns, cd_ns, tcs_ns = parser.feed(ev[1])
                        comp_toks += len(ev[1])
                        if live_tracker is not None:
                            live_tracker.on_delta(chat_id, gen_toks=comp_toks, rd=rd_ns, cd=cd_ns, tcs=tcs_ns)
                    elif kind == "DONE":
                        finish_reason = ev[1]
                        comp_toks = ev[2]
                        decode_ms = ev[3]
                        rd_f, cd_f, tcs_f = parser.finish()
                        if live_tracker is not None and (rd_f or cd_f or tcs_f):
                            live_tracker.on_delta(chat_id, gen_toks=comp_toks, rd=rd_f, cd=cd_f, tcs=tcs_f)
                        break
            finally:
                hb_stop.set()
                hb_thread.join(timeout=2.0)
                if live_tracker is not None:
                    fin_tps = (comp_toks / max(decode_ms / 1000.0, 1e-6)) if decode_ms > 0.0 else None
                    fin_fr = "tool_calls" if (parser.tool_calls and finish_reason == "stop") else finish_reason
                    live_tracker.finish(
                        chat_id,
                        gen_toks=comp_toks,
                        tok_s=fin_tps,
                        finish_reason=fin_fr,
                        error=stream_err or ("client_disconnect" if hb_failed else ""),
                    )

            if hb_failed:
                return

            if stream_err is not None:
                err_body = json.dumps({"error": {"message": stream_err}}, ensure_ascii=False).encode("utf-8")
                with write_lock:
                    try:
                        _send_chunk(err_body)
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                return

            final_fr = "tool_calls" if (parser.tool_calls and finish_reason == "stop") else finish_reason
            msg: Dict[str, Any] = {
                "role": "assistant",
                "content": "".join(parser.content_parts),
            }
            reasoning_str = "".join(parser.reasoning_parts)
            if reasoning_str:
                msg["reasoning_content"] = reasoning_str
            if parser.tool_calls:
                msg["tool_calls"] = parser.tool_calls

            choice_obj: Dict[str, Any] = {"index": 0, "message": msg, "finish_reason": final_fr}
            if return_token_ids:
                choice_obj["token_ids"] = emitted_token_ids
            if want_lp_single and emitted_logprobs and len(emitted_logprobs) == len(emitted_token_ids):
                choice_obj["logprobs"] = emitted_logprobs
            if (want_lp_single or want_depth_tel) and emitted_loop_actions and len(emitted_loop_actions) == len(emitted_token_ids):
                n_t2 = sum(1 for a in emitted_loop_actions if a != 0)
                choice_obj["loop_actions"] = emitted_loop_actions
                choice_obj["p_loop_trace"] = emitted_p_loops
                choice_obj["n_t1"] = len(emitted_loop_actions) - n_t2
                choice_obj["n_t2"] = n_t2

            resp_payload: Dict[str, Any] = {
                "id": chat_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [choice_obj],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_toks + comp_toks,
                    "prompt_tokens_details": {"cached_tokens": cached_prompt_toks},
                },
            }
            if return_token_ids:
                resp_payload["prompt_token_ids"] = prompt_ids
                resp_payload["completion_token_ids"] = emitted_token_ids
                resp_payload["inkd_timing"] = {
                    "prefill_ms": prefill_ms,
                    "decode_ms": decode_ms,
                    "cached_prompt_tokens": cached_prompt_toks,
                }
            if want_lp_single and emitted_logprobs and len(emitted_logprobs) == len(emitted_token_ids):
                resp_payload["completion_logprobs"] = emitted_logprobs
            body = json.dumps(resp_payload, ensure_ascii=False).encode("utf-8")
            with write_lock:
                try:
                    _send_chunk(body)
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenAI-compatible HTTP/SSE server for inkd_worker")
    ap.add_argument("--worker-bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-name", default="inkling-2-small-exl3-2.55bpw")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18091)
    ap.add_argument("--default-effort", type=float, default=0.9)
    ap.add_argument("--default-temperature", type=float, default=0.0,
                    help="Default sampling temperature for /v1/chat/completions when request omits temperature (default 0.0)")
    ap.add_argument("--default-top-p", type=float, default=0.95,
                    help="Default nucleus top_p for /v1/chat/completions when request omits top_p (default 0.95)")
    ap.add_argument("--mtp-ze-tau", type=float, default=0.85,
                    help="Zero-Entropy adaptive extra MTP depth threshold (0=off)")
    ap.add_argument("--mtp-ze-cum", type=float, default=0.55,
                    help="Zero-Entropy cumulative survival floor")
    ap.add_argument("--layer-major-rows", type=int, default=8192,
                    help="Layer-Major whole-prompt MoE super-chunk rows (0=off, 8192=default 793MiB lazy host RAM, 16384=+41%% 128K prefill)")
    ap.add_argument("--max-context", type=int, default=65536)
    ap.add_argument("--kv-init-context", type=int, default=0,
                    help="Initial Global KV ring capacity for dynamic growth (0=auto: 131072 when max_context>131072 & num_slots==1)")
    ap.add_argument("--scratch-context", type=int, default=0,
                    help="Optional asymmetric Bank 1 pure-VRAM scratch KV cap (e.g. 32768) isolating short side-calls from Bank 0")
    ap.add_argument("--elastic-bank1-max-slots", type=int, default=0,
                    help="Elastic Bank-1 subagent pool max concurrent slots (0=disabled, 1..8=enabled; e.g. 8)")
    ap.add_argument("--elastic-bank1-total-context", type=int, default=524288,
                    help="Elastic Bank-1 shared global-token context budget across active Bank-1 slots (default: 524288 = 512K)")
    ap.add_argument("--elastic-bank1-init-ring", type=int, default=8192,
                    help="Elastic Bank-1 initial power-of-2 ring capacity per newly allocated slot (default: 8192)")
    ap.add_argument("--elastic-bank1-idle-reclaim-s", type=float, default=60.0,
                    help="Seconds of Bank-1 idleness before scaling slots K->0 and re-promoting VRAM experts (default: 60.0)")
    ap.add_argument("--elastic-bank1-kv-dir", default="",
                    help="Optional directory for persisted Bank-1 subagent compacted KV snapshots (.kvbin) across restarts & idle reclaim")
    ap.add_argument("--elastic-bank1-kv-max-gib", type=float, default=12.0,
                    help="Strict LRU disk cap in GiB for --elastic-bank1-kv-dir (default: 12.0)")
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--vram-expert-gib", default="auto",
                    help="EXL3 expert VRAM budget in GiB, or 'auto'/0 to pack max experts leaving --vram-headroom GiB")
    ap.add_argument("--vram-headroom", type=float, default=0.60,
                    help="Auto-pack VRAM safety headroom in GiB (default 0.60 GiB for CUDA Graphs + runtime)")
    ap.add_argument("--pinned-ram-gib", type=float, default=140.0)
    ap.add_argument("--ram-expert-gib", type=float, default=-1.0,
                    help="Optional RAM expert cap in GiB (<0 = unlimited/all non-VRAM in RAM; >=0 = Cold-NVMe tail tier)")
    ap.add_argument("--dense-fmt", default="mxfp8")
    ap.add_argument("--mtp", type=int, default=1)
    ap.add_argument("--mtp-fmt", default="nvfp4")
    ap.add_argument("--mtp-depth", type=int, default=6)
    ap.add_argument("--mtp-device-chain", type=int, default=1,
                    help="ds41d Ch. 154 full 5-layer MTP draft + Markov CUDA Graph (0|1)")
    ap.add_argument("--mtp-vocab-cut", type=int, default=0,
                    help="ds41d Ch. 151 pruned MTP draft LM head rows (0=full vocab)")
    ap.add_argument("--mtp-hot-vocab", default="",
                    help="Optional NVFP4 hot-vocab draft LM head size (e.g. 32768) or path to hot token ID map")
    ap.add_argument("--mtp-weights", default="",
                    help="Optional alternate DSpark MTP safetensors path (default: <model_dir>/mtp.safetensors)")
    ap.add_argument("--shared-experts", default="",
                    help="Optional 48L grafted shared experts safetensors path (enables top-6 + 1 shared mode)")
    ap.add_argument("--shared-fmt", default="nvfp4",
                    help="Quantization format for 48L grafted shared experts: nvfp4 (0.85 GiB), mxfp8, bf16")
    ap.add_argument("--mtp-stop-conf", type=float, default=0.0,
                    help="Adaptive MTP draft confidence stop threshold (0=fixed depth, e.g. 0.65)")
    ap.add_argument("--mtp-min-depth", type=int, default=2,
                    help="Minimum MTP draft depth before confidence early-stop triggers (default 2)")
    ap.add_argument("--mtp-draft-temp-scale", type=float, default=0.0,
                    help="Lossless Leviathan MTP draft temp scale (0.0=exact one-hot greedy draft; 0.4-0.6=sharpened stochastic q_draft)")
    ap.add_argument("--suffix-draft", type=int, default=1,
                    help="ds41d Ch. 72 exact suffix drafting from live context (0|1)")
    ap.add_argument("--batch-suffix-draft", type=int, default=0,
                    help="Track B3 multi-slot (num_slots > 1) lossless batched suffix copy-drafting with exact target logprobs (0|1; ignored when num_slots==1)")
    ap.add_argument("--batch-spec-depth", type=int, default=3,
                    help="Track B3 max suffix draft tokens per slot for --batch-suffix-draft 1 (1..3, default 3)")
    ap.add_argument("--h1", type=int, default=0,
                    help="ds41d Ch. 47 exact stopping-time mid-forward MTP verify-row cutoff (0|1)")
    ap.add_argument("--h1-theta", type=float, default=2.5,
                    help="ds41d Ch. 47 H1 extrapolated cost/worth cutoff threshold")
    ap.add_argument("--h1-ram-ms", type=float, default=0.24,
                    help="ds41d Ch. 47 H1 private cold-RAM expert load cost in ms")
    ap.add_argument("--hot-map", default="")
    ap.add_argument("--dsa-weights", default="")
    ap.add_argument("--dsa-topk", type=int, default=2048)
    ap.add_argument("--dsa-virt-c", type=float, default=0.25)
    ap.add_argument("--kv-fp8", type=int, default=1)
    ap.add_argument("--shadow-kv", type=int, default=0,
                    help="100%% lossless ShadowKV + DSA paged hot-VRAM / lazy pinned-RAM cold KV (0|1; requires kv_fp8=1, dsa-weights, num-slots=1)")
    ap.add_argument("--shadow-kv-cache-tokens", type=int, default=98304,
                    help="Per-KV-head GPU hot KV pool size in tokens for --shadow-kv 1 (default 98304 -> ~1.56 GiB across 8 Global layers, 12288 8-tok pages/head)")
    ap.add_argument("--scratch-shadow-cache-tokens", type=int, default=16384,
                    help="Per-KV-head GPU hot KV pool size in tokens for Bank-1 scratch ShadowKV (default 16384; set 32768 to avoid overflows on 18K-32K side-calls)")
    ap.add_argument("--shadow-kv-admit", type=int, default=2,
                    help="ShadowKV MTP admission filter (0=all, 1=anchor-or-2hit, 2=2hit-only; default 2)")
    ap.add_argument("--shadow-kv-max-promote", type=int, default=384,
                    help="Max Clock-LRU page promotions per (layer,head) per MTP step (0=uncapped; default 384)")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--dyn-cache", type=int, default=1,
                    help="Enable SLRU dynamic VRAM expert cache promotion during decode (0|1, default 1)")
    ap.add_argument("--lookahead-max", "--lookahead", dest="lookahead_max", type=int, default=0,
                    help="Max speculative RAM experts prefetched per layer during decode (0=off; CUDA-Graph + Dual-CE safe)")
    ap.add_argument("--lookahead-min-layer", type=int, default=4,
                    help="Minimum layer index for speculative expert lookahead (default 4)")
    ap.add_argument("--strict-temp", type=int, default=0)
    ap.add_argument("--adapter", default="", help="Optional initial hot-loadable L0..47 LoRA/router/AttnRes safetensors adapter")
    ap.add_argument("--loop-b5", type=int, default=-1,
                    help="Native StepFun B5 (L30..35) loop execution (-1=auto when adapter has loop_b5.*, 0=force off, 1=pin L30..35 & enable)")
    ap.add_argument("--loop-b5-tau-halt", type=float, default=0.5,
                    help="Deterministic B5 loop halt threshold on p_loop during decode (default 0.5)")
    ap.add_argument("--loop-b5-prefill-t2", type=int, default=1,
                    help="Run unconditional T=2 B5 loop during prompt prefill (0|1, default 1)")
    ap.add_argument("--loop-b5-stochastic", type=int, default=0,
                    help="Sample stochastic a_t ~ Bernoulli(p_loop) during decode for Stage-2B RL (0|1, default 0)")
    ap.add_argument("--loop-b5-sparse-p2", type=int, default=1,
                    help="Compact active T=2 rows only during MTP Pass-2 decode (0|1, default 1)")
    ap.add_argument("--loop-b5-pin-mode", default="auto", choices=["auto", "full", "knapsack"],
                    help="B5 expert VRAM placement mode: auto (knapsack w/ hot-map), full (pin all 2304 B5), or knapsack")
    ap.add_argument("--num-slots", "--max-slots", dest="num_slots", type=int, default=1,
                    help="Number of independent KV/conv slots (1..8) for Option A+ continuous batched decoding")
    ap.add_argument("--continuous-batching", type=int, default=-1,
                    help="Enable continuous batching + prefix-affinity scheduler for /v1/chat/completions (0|1; default: auto=1 when num_slots > 1)")
    ap.add_argument("--cb-coalesce-ms", type=float, default=2.0,
                    help="Idle coalesce window in ms before cold-start PREFILL_MULTI (default 2.0)")
    ap.add_argument("--cb-mixed-budget", type=int, default=512,
                    help="Track B1 max tokens per unified STEP_MIXED prefill+decode sweep when num_slots > 1 (0 disables STEP_MIXED, default 512)")
    ap.add_argument("--cb-shared-prefix-min", type=int, default=256,
                    help="Track B2 min shared Turn-0 prefix tokens to deduplicate via FORK_SLOT in ContinuousBatchScheduler (default 256)")
    ap.add_argument("--dual-bank-concurrency", type=int, default=-1,
                    help="Enable 2-bank cooperative interleaved concurrency (Bank 0 foreground + Bank 1 compaction/side-calls) when num_slots==1 and scratch_context>0 (-1=auto, 0=off, 1=on)")
    ap.add_argument("--bank-fg-steps", type=int, default=2,
                    help="Foreground (Bank 0) MTP decode steps per cycle when both banks are decoding (default: 2 -> 2:1 weighting)")
    ap.add_argument("--bank-bg-steps", type=int, default=1,
                    help="Background/compaction (Bank 1) MTP decode steps per cycle when both banks are decoding (default: 1 -> 2:1 weighting)")
    ap.add_argument("--bank-fg-prefill-chunk-busy", type=int, default=2048,
                    help="Bank 0 prefill slice size when Bank 1 is concurrently active (default: 2048)")
    ap.add_argument("--bank-bg-prefill-chunk", type=int, default=2048,
                    help="Bank 1 solo prefill slice size so foreground preemption latency stays <1s (default: 2048)")
    ap.add_argument("--bank-bg-prefill-chunk-busy", type=int, default=1024,
                    help="Bank 1 prefill slice size while Bank 0 is actively decoding (default: 1024)")
    ap.add_argument("--bank-fg-steps-per-bg-pf", type=int, default=4,
                    help="Bank 0 decode steps per Bank 1 prefill slice while Bank 0 decodes & Bank 1 prefills (default: 4)")
    ap.add_argument("--l2-prefetch", type=int, default=1,
                    help="ds41d Ch. 127 async Blackwell L2 prefetch of dense projections (0=off, 1=normal, 2=evict_last)")
    ap.add_argument("--l2-prefetch-mib", type=int, default=48,
                    help="Per-stage L2 prefetch budget in MiB (default 48 MiB of 128 MiB L2)")
    ap.add_argument("--moe-spin-us", type=int, default=2000,
                    help="ds41d Ch. 83 zero-sleep mapped spin timeout in microseconds before OS sleep fallback")
    ap.add_argument("--gpu-route", default="1",
                    help="ds41d Ch. 83 GPU-side decode route plan (0|1|check)")
    ap.add_argument("--vision", default="auto", choices=["auto", "eager", "off"],
                    help="Native Inkling-2 vision tower mode: auto=lazy load on first image (default), eager=preload, off=disable")
    ap.add_argument("--vision-device", default="cpu",
                    help="Device for Inkling-2 vision tower (default: cpu -> 0 MiB GPU VRAM)")
    ap.add_argument("--vision-dtype", default="bfloat16", choices=["bfloat16", "float32", "auto"],
                    help="Dtype for Inkling-2 vision tower (default: bfloat16)")
    ap.add_argument("--vision-cache-size", type=int, default=64,
                    help="SHA256-keyed LRU cache entries for encoded images (default: 64)")
    ap.add_argument("--vision-max-side", type=int, default=4096,
                    help="Max image side in pixels before aspect-preserving downscale (default: 4096)")
    ap.add_argument("--vision-max-tokens", type=int, default=2500,
                    help="Max visual tokens per image before aspect-preserving downscale (default: 2500)")
    ap.add_argument("--cot-stream-file", default="", help="Optional path to flush live token-by-token CoT stream")
    ap.add_argument(
        "--live-feed-dir",
        default=os.environ.get("S0MA_LIVE_FEED_DIR", "/tmp/s0ma-live-feed"),
        help="Directory for atomic `inkd_<port>.json` live generation snapshots consumed by s0ma Alt+L -> 5 Live ('' disables file write, keeps GET /v1/live)",
    )
    ap.add_argument("--kv-cache-file", default="",
                    help="Optional NVMe persistence file for Bank-0 ShadowKV cache (auto-loads on start, auto-saves on QUIT / large prefills)")
    ap.add_argument("--strip-old-thinking", type=int, default=0,
                    help="1 = strip reasoning_content from completed assistant turns before the last user message (keeps current-turn tool CoT intact)")
    ap.add_argument("--strip-thinking-bucket-chars", type=int, default=0,
                    help="Quantize --strip-old-thinking cutoff to multiples of N non-thinking chars (e.g. 120000) so role=user tool turns preserve 99%%+ KV prefix hits")
    ap.add_argument("--trim-loop-thinking", type=int, default=0,
                    help="1 = collapse verbatim repetition cycles at the tail of reasoning_content before re-injection")
    ap.add_argument("--steer-vec", default="",
                    help="Optional [48, 4608] FP32 unit steering vectors binary for runtime directional ablation")
    ap.add_argument("--steer-scale", type=float, default=0.0,
                    help="Initial steering strength (0.0 = disabled; hot-tunable via POST /v1/steer)")
    ap.add_argument("--steer-l0", type=int, default=12,
                    help="First layer index (inclusive) for runtime steering (default: 12)")
    ap.add_argument("--steer-l1", type=int, default=47,
                    help="Last layer index (inclusive) for runtime steering (default: 47)")
    ap.add_argument("--steer-mode", type=int, default=0,
                    help="Steering mode: 0 = clamped ReLU ablation, 1 = full projection ablation, 2 = constant subtraction")
    args = ap.parse_args()

    codec = InklingChatCodec(
        args.model,
        strip_old_thinking=bool(args.strip_old_thinking),
        trim_loop_thinking=bool(args.trim_loop_thinking),
        strip_thinking_bucket_chars=args.strip_thinking_bucket_chars,
    )
    vision_encoder: Optional[InklingVisionEncoder] = None
    if args.vision != "off":
        vision_encoder = InklingVisionEncoder(
            model_dir=args.model,
            device=args.vision_device,
            dtype=args.vision_dtype,
            cache_maxsize=args.vision_cache_size,
            max_side=args.vision_max_side,
            max_tokens=args.vision_max_tokens,
        )
        if args.vision == "eager":
            vision_encoder.ensure_loaded()
            sys.stderr.write(
                f"[inkd-server] Vision tower eagerly loaded ({vision_encoder.loaded_key_count} tensors "
                f"in {vision_encoder.load_ms:.0f}ms on {args.vision_device}/{args.vision_dtype})\n"
            )
    wcmd = [
        args.worker_bin,
        "--model", args.model,
        "--mtp-ze-tau", str(args.mtp_ze_tau),
        "--mtp-ze-cum", str(args.mtp_ze_cum),
        "--layer-major-rows", str(args.layer_major_rows),
        "--max-context", str(args.max_context),
        "--kv-init-context", str(args.kv_init_context),
        "--scratch-context", str(args.scratch_context),
        "--chunk", str(args.chunk),
        "--vram-expert-gib", str(args.vram_expert_gib),
        "--vram-headroom", str(args.vram_headroom),
        "--pinned-ram-gib", str(args.pinned_ram_gib),
        "--ram-expert-gib", str(args.ram_expert_gib),
        "--dense-fmt", args.dense_fmt,
        "--mtp", str(args.mtp),
        "--mtp-fmt", args.mtp_fmt,
        "--mtp-depth", str(args.mtp_depth),
        "--mtp-device-chain", str(args.mtp_device_chain),
        "--mtp-vocab-cut", str(args.mtp_vocab_cut),
        "--mtp-stop-conf", str(args.mtp_stop_conf),
        "--mtp-min-depth", str(args.mtp_min_depth),
        "--mtp-draft-temp-scale", str(args.mtp_draft_temp_scale),
        "--suffix-draft", str(args.suffix_draft),
        "--h1", str(args.h1),
        "--h1-theta", str(args.h1_theta),
        "--h1-ram-ms", str(args.h1_ram_ms),
        "--dsa-topk", str(args.dsa_topk),
        "--dsa-virt-c", str(args.dsa_virt_c),
        "--kv-fp8", str(args.kv_fp8),
        "--shadow-kv", str(args.shadow_kv),
        "--shadow-kv-cache-tokens", str(args.shadow_kv_cache_tokens),
        "--scratch-shadow-cache-tokens", str(args.scratch_shadow_cache_tokens),
        "--shadow-kv-admit", str(args.shadow_kv_admit),
        "--shadow-kv-max-promote", str(args.shadow_kv_max_promote),
        "--threads", str(args.threads),
        "--dyn-cache", str(args.dyn_cache),
        "--lookahead-max", str(args.lookahead_max),
        "--lookahead-min-layer", str(args.lookahead_min_layer),
        "--strict-temp", str(args.strict_temp),
        "--num-slots", str(args.num_slots),
        "--l2-prefetch", str(args.l2_prefetch),
        "--l2-prefetch-mib", str(args.l2_prefetch_mib),
        "--moe-spin-us", str(args.moe_spin_us),
        "--gpu-route", str(args.gpu_route),
        "--loop-b5-tau-halt", str(args.loop_b5_tau_halt),
        "--loop-b5-prefill-t2", str(args.loop_b5_prefill_t2),
        "--loop-b5-stochastic", str(args.loop_b5_stochastic),
        "--loop-b5-sparse-p2", str(args.loop_b5_sparse_p2),
        "--loop-b5-pin-mode", str(args.loop_b5_pin_mode),
    ]
    if (args.num_slots > 1 or args.elastic_bank1_max_slots > 0) and args.batch_suffix_draft:
        wcmd += [
            "--batch-suffix-draft", "1",
            "--batch-spec-depth", str(args.batch_spec_depth),
        ]
    if args.elastic_bank1_max_slots > 0:
        wcmd += [
            "--elastic-bank1-max-slots", str(args.elastic_bank1_max_slots),
            "--elastic-bank1-total-context", str(args.elastic_bank1_total_context),
            "--elastic-bank1-init-ring", str(args.elastic_bank1_init_ring),
        ]
    if args.mtp_hot_vocab:
        wcmd += ["--mtp-hot-vocab", str(args.mtp_hot_vocab)]
    if args.mtp_weights:
        wcmd += ["--mtp-weights", str(args.mtp_weights)]
    if args.shared_experts:
        wcmd += ["--shared-experts", str(args.shared_experts), "--shared-fmt", str(args.shared_fmt)]
    if args.loop_b5 >= 0:
        wcmd += ["--loop-b5", str(args.loop_b5)]
    if args.hot_map:
        wcmd += ["--hot-map", args.hot_map]
    if args.dsa_weights:
        wcmd += ["--dsa-weights", args.dsa_weights]
    if args.adapter:
        wcmd += ["--adapter", args.adapter]
    if args.kv_cache_file:
        wcmd += ["--kv-cache-file", args.kv_cache_file]
    if args.steer_vec:
        wcmd += [
            "--steer-vec", str(args.steer_vec),
            "--steer-scale", str(args.steer_scale),
            "--steer-l0", str(args.steer_l0),
            "--steer-l1", str(args.steer_l1),
            "--steer-mode", str(args.steer_mode),
        ]

    worker = WorkerClient(wcmd, initial_adapter=args.adapter)
    worker.steer_state = {
        "vec": str(args.steer_vec or ""),
        "scale": float(args.steer_scale),
        "l0": int(args.steer_l0),
        "l1": int(args.steer_l1),
        "mode": int(args.steer_mode),
    }
    if args.kv_init_context > 0 and getattr(worker, "kv_init_context", 0) <= 0:
        worker.kv_init_context = int(args.kv_init_context)
    cb_enabled = (worker.num_slots > 1) if args.continuous_batching < 0 else (args.continuous_batching != 0 and worker.num_slots > 1)
    eb1_enabled = (
        not cb_enabled
        and worker.num_slots == 1
        and int(args.elastic_bank1_max_slots) > 0
    )
    db_enabled = eb1_enabled or (
        (not cb_enabled and worker.num_slots == 1 and worker.scratch_context > 0)
        if args.dual_bank_concurrency < 0
        else (not cb_enabled and args.dual_bank_concurrency != 0 and worker.num_slots == 1 and worker.scratch_context > 0)
    )
    live_tracker = LiveGenTracker(
        host=args.host,
        port=args.port,
        model_name=args.model_name,
        worker=worker,
        feed_dir=args.live_feed_dir,
    )
    eff_full_chunk = (
        max(args.chunk, args.layer_major_rows)
        if (args.num_slots == 1 and args.layer_major_rows > args.chunk)
        else args.chunk
    )
    eff_cb_mixed_budget = int(args.cb_mixed_budget)
    if args.loop_b5 != 0 and eff_cb_mixed_budget > 1024:
        sys.stderr.write(f"[inkd-server] Clamping --cb-mixed-budget {eff_cb_mixed_budget} -> 1024 (loop_b5 max_step_rows cap)\n")
        eff_cb_mixed_budget = 1024
    handler_cls = make_handler(
        codec, worker, args.model_name, args.default_effort,
        cot_log_path=args.cot_stream_file,
        continuous_batching=cb_enabled,
        cb_coalesce_ms=args.cb_coalesce_ms,
        cb_mixed_budget=eff_cb_mixed_budget,
        cb_shared_prefix_min=args.cb_shared_prefix_min,
        dual_bank_concurrency=db_enabled,
        full_chunk=eff_full_chunk,
        bank_fg_steps=args.bank_fg_steps,
        bank_bg_steps=args.bank_bg_steps,
        bank_fg_prefill_chunk_busy=args.bank_fg_prefill_chunk_busy,
        bank_bg_prefill_chunk=args.bank_bg_prefill_chunk,
        bank_bg_prefill_chunk_busy=args.bank_bg_prefill_chunk_busy,
        bank_fg_steps_per_bg_pf=args.bank_fg_steps_per_bg_pf,
        vision_encoder=vision_encoder,
        default_temperature=args.default_temperature,
        default_top_p=args.default_top_p,
        live_tracker=live_tracker,
        elastic_bank1_max_slots=(args.elastic_bank1_max_slots if eb1_enabled else 0),
        elastic_bank1_total_context=args.elastic_bank1_total_context,
        elastic_bank1_init_ring=args.elastic_bank1_init_ring,
        elastic_bank1_idle_reclaim_s=args.elastic_bank1_idle_reclaim_s,
        elastic_bank1_kv_dir=args.elastic_bank1_kv_dir,
        elastic_bank1_kv_max_gib=args.elastic_bank1_kv_max_gib,
    )
    httpd = ThreadingHTTPServer((args.host, args.port), handler_cls)

    def _sig_handler(signum: int, _frame: Any) -> None:
        sys.stderr.write(f"[inkd-server] Caught signal {signum}, shutting down...\n")
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    eb1_banner = (
        f", elastic_bank1={args.elastic_bank1_max_slots}x"
        f"init={args.elastic_bank1_init_ring}/tot={args.elastic_bank1_total_context}"
        f"/idle={args.elastic_bank1_idle_reclaim_s:.0f}s"
        f"{('/kv_dir=' + args.elastic_bank1_kv_dir) if args.elastic_bank1_kv_dir else ''}"
        if eb1_enabled
        else ""
    )
    sys.stderr.write(
        f"[inkd-server] Listening on http://{args.host}:{args.port}/v1 "
        f"(model={args.model_name}, default_effort={args.default_effort}, "
        f"default_temp={args.default_temperature}, default_top_p={args.default_top_p}, "
        f"num_slots={worker.num_slots}, scratch_context={worker.scratch_context}, "
        f"continuous_batching={int(cb_enabled)}, dual_bank_concurrency={int(db_enabled)} "
        f"[{args.bank_fg_steps}:{args.bank_bg_steps}]{eb1_banner}, vision={args.vision}:{args.vision_device})\n"
    )
    sys.stderr.flush()
    try:
        httpd.serve_forever()
    finally:
        if handler_cls.live is not None:
            handler_cls.live.close()
        if handler_cls.cb_scheduler is not None:
            handler_cls.cb_scheduler.close()
        if handler_cls.dual_bank_scheduler is not None:
            handler_cls.dual_bank_scheduler.close()
        worker.close()
        httpd.server_close()


if __name__ == "__main__":
    main()
