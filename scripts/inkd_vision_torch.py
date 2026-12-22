#!/usr/bin/env python3
"""PyTorch/PIL/safetensors backend for `inkd_vision.py`, imported lazily on first image request."""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Exact upstream HF `transformers.vision_utils` & `modeling_inkling2` helpers
# ---------------------------------------------------------------------------

def _interpolation_axis_taps_weights(
    index: torch.Tensor,
    size: torch.Tensor,
    side: int,
    mode: str = "bilinear",
    align_corners: bool = False,
    padding: str = "border",
) -> Tuple[torch.Tensor, torch.Tensor]:
    index = index.to(torch.float32)
    if align_corners:
        src = index * (side - 1) / torch.clamp(size - 1, min=1)
    else:
        src = (index + 0.5) * side / size - 0.5
    floor = torch.floor(src)
    if mode == "bilinear":
        offsets = torch.arange(0, 2, device=index.device)
    else:
        raise ValueError(f"Unsupported interpolation mode: {mode!r}")
    raw_taps = floor.long()[:, None] + offsets
    taps = raw_taps.clamp(0, side - 1)
    distance = (src[:, None] - floor[:, None] - offsets).abs()
    weights = (1.0 - distance).clamp(min=0.0)
    if padding == "zeros":
        weights = weights * ((raw_taps >= 0) & (raw_taps <= side - 1))
    return taps, weights


def get_vision_interpolation_indices_and_weights(
    grid_thw: torch.Tensor,
    num_grid_per_side: int,
    mode: str = "bilinear",
    align_corners: bool = False,
    spatial_merge_size: int = 2,
    padding: str = "border",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact match to `transformers.vision_utils.get_vision_interpolation_indices_and_weights`."""
    side = num_grid_per_side
    merge = spatial_merge_size
    device = grid_thw.device

    counts = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
    heights = torch.repeat_interleave(grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(int(counts.sum().item()), device=device) - starts) % (heights * widths)

    blocks_w = widths // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row
    col = block_col * merge + in_col

    h_taps, h_weights = _interpolation_axis_taps_weights(row, heights, side, mode, align_corners, padding)
    w_taps, w_weights = _interpolation_axis_taps_weights(col, widths, side, mode, align_corners, padding)
    n = h_taps.shape[1]
    indices = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, n * n)
    weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, n * n)
    return indices, weights


def get_vision_position_ids(grid_thw: torch.Tensor, spatial_merge_size: int) -> torch.Tensor:
    """Exact match to `transformers.vision_utils.get_vision_position_ids`."""
    device = grid_thw.device
    position_ids = []
    for t, h, w in grid_thw.tolist():
        hpos_ids, wpos_ids = torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        block_shape = (h // spatial_merge_size, spatial_merge_size, w // spatial_merge_size, spatial_merge_size)
        hpos_ids = hpos_ids.reshape(block_shape).transpose(1, 2).flatten()
        wpos_ids = wpos_ids.reshape(block_shape).transpose(1, 2).flatten()
        position_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
    return torch.cat(position_ids, dim=0)


def rotate_pairwise(x: torch.Tensor) -> torch.Tensor:
    """Rotates each interleaved channel pair `(x1, x2)` to `(-x2, x1)`."""
    x = x.view(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    qf, kf = q.float(), k.float()
    cosf = cos.unsqueeze(-2).float()
    sinf = sin.unsqueeze(-2).float()
    q_embed = (qf * cosf) + (rotate_pairwise(qf) * sinf)
    k_embed = (kf * cosf) + (rotate_pairwise(kf) * sinf)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


# ---------------------------------------------------------------------------
# Exact upstream `Inkling2ImageProcessor`
# ---------------------------------------------------------------------------

class Inkling2ImageProcessor:
    """Exact pure-PIL/PyTorch implementation of upstream `Inkling2ImageProcessor`."""

    def __init__(
        self,
        tile_height: int = 40,
        tile_width: int = 40,
        image_mean: Sequence[float] = (0.5, 0.5, 0.5),
        image_std: Sequence[float] = (0.5, 0.5, 0.5),
        rescale_factor: float = 1.0 / 255.0,
        max_side: int = 4096,
        max_tokens: int = 2500,
    ):
        self.tile_height = int(tile_height)
        self.tile_width = int(tile_width)
        self.image_mean = [float(x) for x in image_mean]
        self.image_std = [float(x) for x in image_std]
        self.rescale_factor = float(rescale_factor)
        self.max_side = int(max_side)
        self.max_tokens = int(max_tokens)

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str,
        max_side: int = 4096,
        max_tokens: int = 2500,
    ) -> "Inkling2ImageProcessor":
        proc_path = os.path.join(model_dir, "processor_config.json")
        if os.path.isfile(proc_path):
            with open(proc_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            ip = cfg.get("image_processor", cfg)
            sz = ip.get("size") or {}
            return cls(
                tile_height=int(sz.get("height", 40)),
                tile_width=int(sz.get("width", 40)),
                image_mean=ip.get("image_mean", [0.5, 0.5, 0.5]),
                image_std=ip.get("image_std", [0.5, 0.5, 0.5]),
                rescale_factor=float(ip.get("rescale_factor", 1.0 / 255.0)),
                max_side=max_side,
                max_tokens=max_tokens,
            )
        return cls(max_side=max_side, max_tokens=max_tokens)

    def _maybe_downscale(
        self,
        img: Image.Image,
        detail: Optional[str] = None,
    ) -> Image.Image:
        """Aspect-preserving downscale ONLY when image exceeds max_side/max_tokens or detail='low'."""
        w, h = img.size
        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid image dimensions: {w}x{h}")

        eff_max_side = self.max_side
        eff_max_tokens = self.max_tokens
        if isinstance(detail, str) and detail.strip().lower() == "low":
            eff_max_side = min(eff_max_side, 640)
            eff_max_tokens = min(eff_max_tokens, 256)

        scale = 1.0
        if eff_max_side > 0 and max(w, h) > eff_max_side:
            scale = min(scale, eff_max_side / float(max(w, h)))

        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

        if eff_max_tokens > 0:
            cur_toks = math.ceil(new_h / self.tile_height) * math.ceil(new_w / self.tile_width)
            if cur_toks > eff_max_tokens:
                # Shrink conservatively so ceil(h/40)*ceil(w/40) <= eff_max_tokens
                area_scale = math.sqrt(float(eff_max_tokens) / float(cur_toks))
                new_w = max(1, int(math.floor(new_w * area_scale)))
                new_h = max(1, int(math.floor(new_h * area_scale)))
                while (
                    math.ceil(new_h / self.tile_height) * math.ceil(new_w / self.tile_width) > eff_max_tokens
                    and (new_w > self.tile_width or new_h > self.tile_height)
                ):
                    new_w = max(1, int(math.floor(new_w * 0.96)))
                    new_h = max(1, int(math.floor(new_h * 0.96)))

        if new_w != w or new_h != h:
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        return img

    @staticmethod
    def _pil_to_rgb_chw_u8(img: Image.Image) -> torch.Tensor:
        """Exact match to `Inkling2ImageProcessor.process_image` + `convert_to_rgb`."""
        has_alpha = bool(getattr(img, "has_transparency_data", False)) or img.mode in ("RGBA", "LA", "PA")
        if has_alpha:
            rgba_np = np.asarray(img.convert("RGBA"), dtype=np.uint8)
            rgba = torch.from_numpy(rgba_np.copy()).permute(2, 0, 1)  # [4, H, W] uint8
            height, width = rgba.shape[-2:]
            rows = torch.arange(height, dtype=torch.int32)[:, None] // 8
            cols = torch.arange(width, dtype=torch.int32)[None, :] // 8
            background = torch.where((rows + cols) % 2 == 0, 204, 153)
            rgba_i32 = rgba.to(torch.int32)
            alpha = rgba_i32[3:4]
            rgb = ((rgba_i32[:3] * alpha + background * (255 - alpha) + 127) // 255).to(torch.uint8)
            return rgb
        rgb_np = np.asarray(img.convert("RGB"), dtype=np.uint8)
        return torch.from_numpy(rgb_np.copy()).permute(2, 0, 1)  # [3, H, W] uint8

    def preprocess(
        self,
        image: Image.Image,
        detail: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        """Preprocesses one PIL image into `(pixel_values, image_grid_thw, width, height)`.

        Returns:
          pixel_values: `[rows*cols, tile_height, tile_width, 3]` float32 tensor.
          image_grid_thw: `[1, 3]` int64 tensor `[[1, rows, cols]]`.
          width, height: effective pixel dimensions after optional safety downscale.
        """
        img = ImageOps.exif_transpose(image)
        img = self._maybe_downscale(img, detail=detail)
        width, height = img.size

        chw = self._pil_to_rgb_chw_u8(img)  # [3, H, W] uint8
        channels, h, w = chw.shape
        rows = math.ceil(h / self.tile_height)
        cols = math.ceil(w / self.tile_width)
        pad_h = rows * self.tile_height - h
        pad_w = cols * self.tile_width - w

        # Upstream Inkling2ImageProcessor pads right & bottom with -1.0 on the 0-255 scale!
        x = chw.to(torch.float32)
        if pad_w > 0 or pad_h > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=-1.0)

        # Rescale & normalize: (x * rescale_factor - mean) / std
        mean = torch.tensor(self.image_mean, dtype=torch.float32).view(channels, 1, 1)
        std = torch.tensor(self.image_std, dtype=torch.float32).view(channels, 1, 1)
        x = (x * self.rescale_factor - mean) / std

        # Cut into raster-ordered [rows*cols, tile_height, tile_width, 3]
        pixel_values = (
            x.reshape(channels, rows, self.tile_height, cols, self.tile_width)
            .permute(1, 3, 2, 4, 0)
            .flatten(0, 1)
            .contiguous()
        )
        image_grid_thw = torch.tensor([[1, rows, cols]], dtype=torch.long)
        return pixel_values, image_grid_thw, width, height


# ---------------------------------------------------------------------------
# Exact upstream `Inkling2VisionModel` (native checkpoint key names!)
# ---------------------------------------------------------------------------

class _LayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _VisionMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.c_fc = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.c_proj = nn.Linear(intermediate_size, hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(x), approximate="none"))


class _VisionAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = hidden_states.shape[0]
        q = self.q_proj(hidden_states).view(seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(seq_len, self.num_heads, self.head_dim)

        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)

        # [1, num_heads, seq_len, head_dim] (contiguous unlocks fast CPU Flash SDPA)
        q = q.transpose(0, 1).unsqueeze(0).contiguous()
        k = k.transpose(0, 1).unsqueeze(0).contiguous()
        v = v.transpose(0, 1).unsqueeze(0).contiguous()

        if cu_seqlens.numel() == 2:
            # Fast single-image path (no split/cat overhead)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
            attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(seq_len, self.hidden_size)
        else:
            lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
            q_splits = torch.split(q, lengths, dim=2)
            k_splits = torch.split(k, lengths, dim=2)
            v_splits = torch.split(v, lengths, dim=2)
            outs = []
            for qs, ks, vs in zip(q_splits, k_splits, v_splits):
                o = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=None, dropout_p=0.0, is_causal=False)
                outs.append(o.squeeze(0).transpose(0, 1))
            attn_out = torch.cat(outs, dim=0).reshape(seq_len, self.hidden_size)

        return self.out_proj(attn_out)


class _VisionEncoderLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int, eps: float):
        super().__init__()
        self.ln_1 = nn.LayerNorm(hidden_size, eps=eps)
        self.self_attn = _VisionAttention(hidden_size, num_heads)
        self.ls_1 = _LayerScale(hidden_size)
        self.ln_2 = nn.LayerNorm(hidden_size, eps=eps)
        self.mlp = _VisionMLP(hidden_size, intermediate_size)
        self.ls_2 = _LayerScale(hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.ls_1(
            self.self_attn(self.ln_1(hidden_states), cu_seqlens=cu_seqlens, cos=cos, sin=sin)
        )
        hidden_states = hidden_states + self.ls_2(self.mlp(self.ln_2(hidden_states)))
        return hidden_states


class _VisionEmbeddings(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        patch_size: int,
        merge_size: int,
        posemb_grid_size: int,
        num_channels: int = 3,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.merge_size = merge_size
        self.grid_size = posemb_grid_size
        self.patch_embedding = nn.Linear(num_channels * patch_size * patch_size, hidden_size, bias=False)
        self.position_embedding = nn.Parameter(torch.empty(posemb_grid_size * posemb_grid_size, hidden_size))
        self.class_embedding = nn.Parameter(torch.empty(hidden_size))
        self.cls_position_embedding = nn.Parameter(torch.empty(hidden_size))

    def forward(
        self,
        pixel_values: torch.Tensor,
        patch_grid_thw: torch.Tensor,
        patch_index: torch.Tensor,
    ) -> torch.Tensor:
        merge, patch = self.merge_size, self.patch_size
        c = pixel_values.shape[-1]
        patches = pixel_values.reshape(-1, merge, patch, merge, patch, c).transpose(2, 3)
        patch_embeddings = self.patch_embedding(patches.reshape(-1, patch * patch * c))

        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            patch_grid_thw,
            num_grid_per_side=self.grid_size,
            mode="bilinear",
            align_corners=False,
            spatial_merge_size=merge,
            padding="border",
        )
        interp_indices = interp_indices.to(pixel_values.device)
        interp_weights = interp_weights.to(pixel_values.device)
        gathered = F.embedding(interp_indices, self.position_embedding)
        position_embeddings = (gathered.float() * interp_weights[:, :, None]).sum(dim=1)
        patch_embeddings = patch_embeddings + position_embeddings.to(patch_embeddings.dtype)

        cls_embedding = (self.class_embedding + self.cls_position_embedding).to(patch_embeddings.dtype)
        total_len = patch_embeddings.shape[0] + int(patch_grid_thw.shape[0])
        embeddings = cls_embedding.unsqueeze(0).expand(total_len, -1).clone()
        embeddings[patch_index] = patch_embeddings
        return embeddings


class _VisionBackbone(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        intermediate_size: int,
        patch_size: int,
        merge_size: int,
        posemb_grid_size: int,
        eps: float,
    ):
        super().__init__()
        self.embeddings = _VisionEmbeddings(hidden_size, patch_size, merge_size, posemb_grid_size)
        self.ln_pre = nn.LayerNorm(hidden_size, eps=eps)
        self.layers = nn.ModuleList(
            [_VisionEncoderLayer(hidden_size, num_heads, intermediate_size, eps) for _ in range(num_layers)]
        )


class Inkling2VisionTower(nn.Module):
    """Exact Inkling-2-Small vision tower matching native `model.visual.*` safetensors keys."""

    def __init__(
        self,
        hidden_size: int = 1024,
        num_hidden_layers: int = 23,
        num_attention_heads: int = 16,
        mlp_ratio: float = 4.0,
        native_patch_size: int = 20,
        adapter_merge_size: int = 2,
        posemb_grid_size: int = 32,
        layer_norm_eps: float = 1e-5,
        projection_hidden_dim: int = 4096,
        projector_bias: bool = False,
        text_hidden_size: int = 4608,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.patch_size = int(native_patch_size)
        self.merge_size = int(adapter_merge_size)
        self.posemb_grid_size = int(posemb_grid_size)
        self.text_hidden_size = int(text_hidden_size)
        intermediate_size = int(self.hidden_size * float(mlp_ratio))

        self.backbone = _VisionBackbone(
            hidden_size=self.hidden_size,
            num_layers=self.num_hidden_layers,
            num_heads=self.num_attention_heads,
            intermediate_size=intermediate_size,
            patch_size=self.patch_size,
            merge_size=self.merge_size,
            posemb_grid_size=self.posemb_grid_size,
            eps=float(layer_norm_eps),
        )
        self.proj_in = nn.Linear(
            self.merge_size * self.merge_size * self.hidden_size,
            int(projection_hidden_dim),
            bias=bool(projector_bias),
        )
        self.proj_out = nn.Linear(
            int(projection_hidden_dim),
            self.text_hidden_size,
            bias=bool(projector_bias),
        )

        # Axial 2D RoPE inverse frequencies (head_dim // 2 spatial dim -> 16 freqs)
        spatial_dim = self.head_dim // 2
        inv_freq = 1.0 / (float(rope_theta) ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @classmethod
    def from_config_dict(cls, cfg: Dict[str, Any]) -> "Inkling2VisionTower":
        vc = cfg.get("vision_config", {})
        tc = cfg.get("text_config", {})
        rope_params = vc.get("rope_parameters") or {}
        rope_theta = float(rope_params.get("rope_theta", vc.get("rope_theta", 10000.0)))
        return cls(
            hidden_size=int(vc.get("hidden_size", 1024)),
            num_hidden_layers=int(vc.get("num_hidden_layers", 23)),
            num_attention_heads=int(vc.get("num_attention_heads", 16)),
            mlp_ratio=float(vc.get("mlp_ratio", 4.0)),
            native_patch_size=int(vc.get("native_patch_size", vc.get("patch_size", 20))),
            adapter_merge_size=int(vc.get("adapter_merge_size", vc.get("spatial_merge_size", 2))),
            posemb_grid_size=int(vc.get("posemb_grid_size", 32)),
            layer_norm_eps=float(vc.get("layer_norm_eps", 1e-5)),
            projection_hidden_dim=int(vc.get("projection_hidden_dim", 4096)),
            projector_bias=bool(vc.get("projector_bias", False)),
            text_hidden_size=int(vc.get("text_hidden_size", tc.get("hidden_size", 4608))),
            rope_theta=rope_theta,
        )

    def _compute_rotary_cos_sin(self, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [N, 2] (col 0 = h, col 1 = w)
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=position_ids.device, dtype=torch.float32)
        cos_hw = freqs.cos()
        sin_hw = freqs.sin()
        # Upstream `recomposition_frequencies`: width FIRST, then height, each interleaved x2!
        cos = torch.cat([cos_hw[:, 1], cos_hw[:, 0]], dim=-1).repeat_interleave(2, dim=-1)
        sin = torch.cat([sin_hw[:, 1], sin_hw[:, 0]], dim=-1).repeat_interleave(2, dim=-1)
        return cos, sin

    @torch.inference_mode()
    def forward(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
        """Runs exact `Inkling2VisionModel` forward and returns `[num_image_tokens, text_hidden_size]`."""
        merge = self.merge_size
        device = self.proj_out.weight.device
        dtype = self.proj_out.weight.dtype

        grid_cpu = image_grid_thw.cpu().long()
        patch_grid_thw = grid_cpu * torch.tensor([1, merge, merge], dtype=torch.long)
        patches_per_image = patch_grid_thw.prod(dim=-1)
        num_patches = int(pixel_values.shape[0]) * (merge * merge)
        cu_seqlens = F.pad((patches_per_image + 1).cumsum(dim=0), (1, 0)).to(torch.int32)

        image_ids = torch.arange(1, patch_grid_thw.shape[0] + 1, dtype=torch.long)
        patch_index = torch.arange(num_patches, dtype=torch.long) + torch.repeat_interleave(image_ids, patches_per_image)
        patch_index_dev = patch_index.to(device)

        pv = pixel_values.to(device=device, dtype=dtype)
        hidden_states = self.backbone.embeddings(pv, patch_grid_thw, patch_index_dev)
        hidden_states = self.backbone.ln_pre(hidden_states)

        # Patches are 1-indexed (row+1, col+1); class token sits at (0, 0).
        pos_patches = get_vision_position_ids(patch_grid_thw, merge).to(device)
        position_ids = pos_patches.new_zeros((hidden_states.shape[0], 2))
        position_ids.index_copy_(0, patch_index_dev, pos_patches + 1)
        cos, sin = self._compute_rotary_cos_sin(position_ids)

        for layer in self.backbone.layers:
            hidden_states = layer(hidden_states, cu_seqlens=cu_seqlens, cos=cos, sin=sin)

        patch_states = hidden_states[patch_index_dev]
        merged = patch_states.reshape(-1, merge * merge * self.hidden_size)
        out = self.proj_out(F.gelu(self.proj_in(merged), approximate="none"))
        return out


# ---------------------------------------------------------------------------
# Lazy-loaded CPU Vision Encoder + OpenAI Image Input Fetching + LRU Cache
# ---------------------------------------------------------------------------

def _find_visual_shards(model_dir: str) -> List[Tuple[str, List[str]]]:
    """Finds safetensors shard(s) containing `model.visual.*` keys."""
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map", {})
        by_shard: Dict[str, List[str]] = {}
        for k, shard in weight_map.items():
            if k.startswith("model.visual."):
                by_shard.setdefault(shard, []).append(k)
        if by_shard:
            return [(os.path.join(model_dir, sh), sorted(ks)) for sh, ks in sorted(by_shard.items())]

    # Fallback: scan dense shards
    fallback = os.path.join(model_dir, "model-dense-00024-of-00024.safetensors")
    if os.path.isfile(fallback):
        with safe_open(fallback, framework="pt", device="cpu") as f:
            ks = sorted(k for k in f.keys() if k.startswith("model.visual."))
        if ks:
            return [(fallback, ks)]

    found: List[Tuple[str, List[str]]] = []
    for fname in sorted(os.listdir(model_dir)):
        if not fname.endswith(".safetensors"):
            continue
        p = os.path.join(model_dir, fname)
        with safe_open(p, framework="pt", device="cpu") as f:
            ks = sorted(k for k in f.keys() if k.startswith("model.visual."))
        if ks:
            found.append((p, ks))
    if not found:
        raise FileNotFoundError(f"No `model.visual.*` weights found in {model_dir}")
    return found

