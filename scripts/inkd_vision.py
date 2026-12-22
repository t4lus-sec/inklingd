#!/usr/bin/env python3
"""Native multimodal vision encoder for Inkling-2-Small in `inkd_v2`.

Implements the exact upstream Hugging Face `Inkling2ImageProcessor` +
`Inkling2VisionModel` architecture (Perception-Encoder-based 23-layer ViT with
bilinear-interpolated 32x32 learned pos embeds, prepended CLS token, pre-LN,
2D axial RoPE with width-then-height pairwise rotation, LayerScale, exact GELU,
2x2 spatial merge, and 2-layer bias-free GELU projector to text_hidden_size=4608).

Key design properties:
  - Lazy-loads ONLY `model.visual.*` (422 dense BF16 tensors) from
    `model-dense-00024-of-00024.safetensors` on the first image request
    (0 ms startup overhead and 0 MB RAM for text-only traffic).
  - Runs on CPU by default (`--vision-device cpu`) so 0 MiB of GPU VRAM is ever
    consumed while `inkd_worker` owns the GPU.
  - SHA256-keyed LRU cache (maxsize=64) so multi-turn follow-ups with the same
    image(s) take 0 ms.
  - Emits compact `IKVE` v1 binary files in `/dev/shm` for `inkd_worker`'s
    `IMG_EMBEDS` handoff and zero-VRAM `d_p` embedding splice.
"""
from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
import struct
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import unquote, urlparse
import urllib.request


IKVE_MAGIC = b"IKVE"
IKVE_VERSION = 1
DEFAULT_IMAGE_TOKEN = "<|unused_200054|>"
DEFAULT_IMAGE_TOKEN_ID = 200054
DEFAULT_CONTENT_IMAGE_TOKEN_ID = 200005
DEFAULT_END_MESSAGE_TOKEN_ID = 200010


@dataclass(frozen=True)
class EncodedImage:
    hash64: int
    num_tokens: int
    grid_h: int
    grid_w: int
    width: int
    height: int
    bf16_bytes: bytes


@dataclass(frozen=True)
class ImageSpan:
    start_pos: int
    num_tokens: int
    hash64: int
    bf16_bytes: bytes
    grid_h: int = 0
    grid_w: int = 0
    width: int = 0
    height: int = 0
    cache_hit: bool = False
    encode_ms: float = 0.0




_TORCH_EXPORTS = {
    "_interpolation_axis_taps_weights",
    "get_vision_interpolation_indices_and_weights",
    "get_vision_position_ids",
    "rotate_pairwise",
    "apply_rotary_pos_emb_vision",
    "Inkling2ImageProcessor",
    "Inkling2VisionTower",
    "_find_visual_shards",
}


def _vision_torch():
    import inkd_vision_torch as _vt
    return _vt


def __getattr__(name: str) -> Any:
    if name in _TORCH_EXPORTS:
        return getattr(_vision_torch(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------
# Lazy-loaded CPU Vision Encoder + OpenAI Image Input Fetching + LRU Cache
# ---------------------------------------------------------------------------


def extract_image_part_source(part: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """Extracts `(url_or_path, detail)` from an OpenAI / HF image content part."""
    ptype = part.get("type")
    detail: Optional[str] = part.get("detail") if isinstance(part.get("detail"), str) else None

    if ptype in ("image_url", "input_image"):
        val = part.get("image_url")
        if isinstance(val, dict):
            url = val.get("url")
            if isinstance(val.get("detail"), str):
                detail = val["detail"]
        elif isinstance(val, str):
            url = val
        else:
            url = part.get("url") or part.get("image")
        if not isinstance(url, str) or not url.strip():
            raise ValueError(f"Missing image URL in content part of type {ptype!r}")
        return url.strip(), detail

    if ptype == "image":
        val = part.get("image") or part.get("url") or part.get("image_url")
        if isinstance(val, dict):
            if isinstance(val.get("detail"), str):
                detail = val["detail"]
            val = val.get("url")
        if not isinstance(val, str) or not val.strip():
            raise ValueError("Missing image source in content part of type 'image'")
        return val.strip(), detail

    raise ValueError(f"Not an image content part: {ptype!r}")


def fetch_image_bytes(
    source: str,
    timeout_sec: float = 15.0,
    max_bytes: int = 50 * 1024 * 1024,
) -> bytes:
    """Loads raw image bytes from data URI, file:// URI, local path, or http(s) URL."""
    src = source.strip()
    if src.startswith("data:"):
        comma = src.find(",")
        if comma < 0:
            raise ValueError("Malformed data: URI (missing comma)")
        header = src[5:comma].lower()
        payload = src[comma + 1 :]
        if ";base64" in header:
            try:
                raw = base64.b64decode(payload, validate=False)
            except Exception as e:
                raise ValueError(f"Invalid base64 image data: {e}") from e
        else:
            raw = unquote(payload).encode("utf-8")
        if len(raw) > max_bytes:
            raise ValueError(f"Decoded image exceeds max_bytes ({len(raw)} > {max_bytes})")
        if not raw:
            raise ValueError("Empty data: image payload")
        return raw

    if src.startswith("http://") or src.startswith("https://"):
        req = urllib.request.Request(
            src,
            headers={"User-Agent": "inkd-v2-vision/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            chunks: List[bytes] = []
            total = 0
            while True:
                buf = resp.read(256 * 1024)
                if not buf:
                    break
                total += len(buf)
                if total > max_bytes:
                    raise ValueError(f"Remote image exceeds max_bytes ({total} > {max_bytes})")
                chunks.append(buf)
            raw = b"".join(chunks)
        if not raw:
            raise ValueError(f"Empty response from image URL: {src}")
        return raw

    if src.startswith("file://"):
        parsed = urlparse(src)
        local_path = unquote(parsed.path)
    else:
        local_path = src

    if not os.path.isfile(local_path):
        raise FileNotFoundError(f"Image file not found: {local_path}")
    sz = os.path.getsize(local_path)
    if sz <= 0:
        raise ValueError(f"Empty image file: {local_path}")
    if sz > max_bytes:
        raise ValueError(f"Image file exceeds max_bytes ({sz} > {max_bytes})")
    with open(local_path, "rb") as f:
        return f.read()


def write_image_embeds_file(path: str, spans: Sequence[ImageSpan], hidden_size: int = 4608) -> None:
    """Writes `IKVE` v1 binary handoff file consumed by `inkd_worker`'s `IMG_EMBEDS` command."""
    expected_row_bytes = int(hidden_size) * 2
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIII", IKVE_MAGIC, IKVE_VERSION, len(spans), int(hidden_size)))
        for sp in spans:
            expected_bytes = int(sp.num_tokens) * expected_row_bytes
            if len(sp.bf16_bytes) != expected_bytes:
                raise ValueError(
                    f"ImageSpan byte mismatch at pos {sp.start_pos}: "
                    f"got {len(sp.bf16_bytes)}, expected {expected_bytes}"
                )
            f.write(struct.pack("<IIQ", int(sp.start_pos), int(sp.num_tokens), int(sp.hash64)))
            f.write(sp.bf16_bytes)


class InklingVisionEncoder:
    """Lazy-loading, LRU-cached, thread-safe Inkling-2-Small vision encoder."""

    def __init__(
        self,
        model_dir: str,
        device: str = "cpu",
        dtype: str = "bfloat16",
        cache_maxsize: int = 64,
        max_side: int = 4096,
        max_tokens: int = 2500,
        fetch_timeout: float = 15.0,
        fetch_max_bytes: int = 50 * 1024 * 1024,
    ):
        self.model_dir = model_dir
        self.device = device
        self.dtype_name = dtype
        self.cache_maxsize = max(0, int(cache_maxsize))
        self.fetch_timeout = float(fetch_timeout)
        self.fetch_max_bytes = int(fetch_max_bytes)

        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
            self._model_cfg = json.load(f)

        self.text_hidden_size = int(self._model_cfg.get("text_config", {}).get("hidden_size", 4608))
        self._max_side = int(max_side)
        self._max_tokens = int(max_tokens)
        self._processor: Optional[Any] = None

        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._tower: Optional[Any] = None
        self._loaded_key_count: int = 0
        self._load_ms: float = 0.0
        self._cache: "OrderedDict[bytes, EncodedImage]" = OrderedDict()

    @property
    def processor(self) -> Any:
        if self._processor is None:
            with self._load_lock:
                if self._processor is None:
                    vt = _vision_torch()
                    self._processor = vt.Inkling2ImageProcessor.from_model_dir(
                        self.model_dir, max_side=self._max_side, max_tokens=self._max_tokens
                    )
        return self._processor

    @property
    def is_loaded(self) -> bool:
        return self._tower is not None

    @property
    def loaded_key_count(self) -> int:
        return self._loaded_key_count

    @property
    def load_ms(self) -> float:
        return self._load_ms

    def _resolve_torch_dtype(self) -> Any:
        vt = _vision_torch()
        d = self.dtype_name.strip().lower()
        if d in ("bf16", "bfloat16", "auto"):
            return vt.torch.bfloat16
        if d in ("fp32", "float32"):
            return vt.torch.float32
        if d in ("fp16", "float16"):
            return vt.torch.float16
        raise ValueError(f"Unsupported vision dtype: {self.dtype_name!r}")

    def ensure_loaded(self) -> Any:
        if self._tower is not None:
            return self._tower
        with self._load_lock:
            if self._tower is not None:
                return self._tower
            vt = _vision_torch()
            t0 = time.perf_counter()
            tower = vt.Inkling2VisionTower.from_config_dict(self._model_cfg)
            shards = vt._find_visual_shards(self.model_dir)
            state_dict: Dict[str, Any] = {}
            prefix = "model.visual."
            for shard_path, keys in shards:
                with vt.safe_open(shard_path, framework="pt", device="cpu") as f:
                    for k in keys:
                        state_dict[k[len(prefix) :]] = f.get_tensor(k)

            missing, unexpected = tower.load_state_dict(state_dict, strict=False)
            if missing or unexpected:
                raise RuntimeError(
                    f"Inkling2VisionTower weight mismatch: missing={missing[:10]} ({len(missing)}), "
                    f"unexpected={unexpected[:10]} ({len(unexpected)})"
                )
            target_dtype = self._resolve_torch_dtype()
            tower.eval()
            tower.to(device=self.device, dtype=target_dtype)
            self._loaded_key_count = len(state_dict)
            self._load_ms = (time.perf_counter() - t0) * 1000.0
            self._tower = tower
            return tower

    def _cache_get(self, key: bytes) -> Optional[EncodedImage]:
        if self.cache_maxsize <= 0:
            return None
        with self._cache_lock:
            val = self._cache.get(key)
            if val is not None:
                self._cache.move_to_end(key)
            return val

    def _cache_put(self, key: bytes, val: EncodedImage) -> None:
        if self.cache_maxsize <= 0:
            return
        with self._cache_lock:
            self._cache[key] = val
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_maxsize:
                self._cache.popitem(last=False)

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._cache.clear()

    def encode_pil(
        self,
        image: Image.Image,
        raw_hash_bytes: Optional[bytes] = None,
        detail: Optional[str] = None,
    ) -> Tuple[EncodedImage, bool, float]:
        """Encodes a PIL Image -> `(EncodedImage, cache_hit, encode_ms)`."""
        t0 = time.perf_counter()
        detail_norm = (detail or "").strip().lower()
        if raw_hash_bytes is None:
            raw_hash_bytes = f"{image.mode}:{image.size[0]}x{image.size[1]}:".encode("ascii") + image.tobytes()

        h_obj = hashlib.sha256()
        h_obj.update(raw_hash_bytes)
        if detail_norm:
            h_obj.update(b"|detail=")
            h_obj.update(detail_norm.encode("utf-8"))
        digest = h_obj.digest()
        hash64 = int.from_bytes(digest[:8], "little", signed=False)

        cached = self._cache_get(digest)
        if cached is not None:
            return cached, True, (time.perf_counter() - t0) * 1000.0

        pixel_values, image_grid_thw, eff_w, eff_h = self.processor.preprocess(image, detail=detail)
        grid_h = int(image_grid_thw[0, 1].item())
        grid_w = int(image_grid_thw[0, 2].item())
        num_tokens = grid_h * grid_w

        tower = self.ensure_loaded()
        with self._infer_lock:
            embeds = tower(pixel_values, image_grid_thw)

        vt = _vision_torch()
        embeds_bf16 = embeds.to(device="cpu", dtype=vt.torch.bfloat16).contiguous()
        if embeds_bf16.shape != (num_tokens, self.text_hidden_size):
            raise RuntimeError(
                f"Unexpected vision output shape {tuple(embeds_bf16.shape)}, "
                f"expected ({num_tokens}, {self.text_hidden_size})"
            )
        if not vt.torch.isfinite(embeds_bf16.float()).all():
            raise RuntimeError("Non-finite values (NaN/Inf) produced by Inkling2VisionTower")

        bf16_bytes = embeds_bf16.view(vt.torch.uint16).numpy().tobytes()
        encoded = EncodedImage(
            hash64=hash64,
            num_tokens=num_tokens,
            grid_h=grid_h,
            grid_w=grid_w,
            width=eff_w,
            height=eff_h,
            bf16_bytes=bf16_bytes,
        )
        self._cache_put(digest, encoded)
        return encoded, False, (time.perf_counter() - t0) * 1000.0

    def encode_bytes(
        self,
        raw_bytes: bytes,
        detail: Optional[str] = None,
    ) -> Tuple[EncodedImage, bool, float]:
        """Encodes raw image bytes with SHA256 LRU cache BEFORE PIL decode on cache hit!"""
        t0 = time.perf_counter()
        detail_norm = (detail or "").strip().lower()
        h_obj = hashlib.sha256()
        h_obj.update(raw_bytes)
        if detail_norm:
            h_obj.update(b"|detail=")
            h_obj.update(detail_norm.encode("utf-8"))
        digest = h_obj.digest()

        cached = self._cache_get(digest)
        if cached is not None:
            return cached, True, (time.perf_counter() - t0) * 1000.0

        vt = _vision_torch()
        with vt.Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            return self.encode_pil(img, raw_hash_bytes=raw_bytes, detail=detail)

    def encode_source(
        self,
        source: str,
        detail: Optional[str] = None,
    ) -> Tuple[EncodedImage, bool, float]:
        raw = fetch_image_bytes(source, timeout_sec=self.fetch_timeout, max_bytes=self.fetch_max_bytes)
        return self.encode_bytes(raw, detail=detail)

    def encode_part(self, part: Dict[str, Any]) -> Tuple[EncodedImage, bool, float]:
        source, detail = extract_image_part_source(part)
        return self.encode_source(source, detail=detail)
