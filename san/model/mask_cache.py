"""Cached mask embeddings for the stage-2 caption training (Talk2DINO's psi).

After stage 1 the masks, the frozen PixelDiT and a parameter-free vision side
(MODEL.CONCEPT.MASK_HEAD.IMAGE_PROJ "norm" / "l2" / "none") no longer change, so what the
mask head embeds for every mask of a training image is fixed. It is computed
once by tools/cache_mask_embeddings.py and psi is trained from it
(tools/train_talk2dino.py) without running PixelDiT again.

Layout of a cache directory:
  meta.pt              settings the tokens depend on (checked by the trainer)
  chunk_00000.pt ...   one file per CHUNK images, sorted by image id:
      image_ids   (n,)          long
      tokens      (n, K, L, C)  fp16  mask tokens before the mask head's layer
                                      combination (SAN.mask_head_tokens) for the
                                      K masks with the highest objectness, L =
                                      MASK_HEAD.LAYERS, sorted by objectness
      objectness  (n, K)        fp16  P(object) of those masks
      area        (n, K)        fp16  their mean mask weight (fraction of the image)
      global      (n, L, C)     fp16  the same for a mask covering the whole image
"""
import glob
import os
from typing import Dict, List

import torch

MASK_CACHE_VERSION = 1
CHUNK = 1000


def chunk_path(cache_dir: str, index: int) -> str:
    return os.path.join(cache_dir, f"chunk_{index:05d}.pt")


def save_meta(cache_dir: str, meta: dict) -> None:
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "meta.pt")
    if os.path.isfile(path):
        old = torch.load(path, map_location="cpu", weights_only=False)
        # Caches older than MASK_HEAD.FEATURE_SPACE / WINDOW.
        defaults = {"feature_space": "token", "window": [0, 0]}
        old = dict(defaults, **old)
        meta = dict(defaults, **meta)
        diff = {k: (old.get(k), v) for k, v in meta.items() if k != "shards" and old.get(k) != v}
        if diff:
            raise ValueError(
                f"{cache_dir!r} holds a cache made with other settings {diff}; use a new directory."
            )
        return
    torch.save(dict(meta, version=MASK_CACHE_VERSION), path)


def load_meta(cache_dir: str) -> dict:
    path = os.path.join(cache_dir, "meta.pt")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path!r} not found: build the cache with tools/cache_mask_embeddings.py.")
    meta = torch.load(path, map_location="cpu", weights_only=False)
    if meta.get("version") != MASK_CACHE_VERSION:
        raise ValueError(f"{path!r}: version {meta.get('version')} != {MASK_CACHE_VERSION}.")
    meta.setdefault("feature_space", "token")  # caches older than MASK_HEAD.FEATURE_SPACE
    return meta


def save_chunk(cache_dir: str, index: int, rows: List[Dict[str, torch.Tensor]]) -> None:
    """rows: one dict per image (image_id, tokens (K, L, C), objectness (K,),
    area (K,), global (L, C)). Written atomically (tmp file + rename), so an
    interrupted run never leaves a truncated chunk behind."""
    out = {
        "image_ids": torch.tensor([int(r["image_id"]) for r in rows], dtype=torch.long),
        "tokens": torch.stack([r["tokens"] for r in rows]).half(),
        "objectness": torch.stack([r["objectness"] for r in rows]).half(),
        "area": torch.stack([r["area"] for r in rows]).half(),
        "global": torch.stack([r["global"] for r in rows]).half(),
    }
    path = chunk_path(cache_dir, index)
    torch.save(out, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_cache(cache_dir: str, top_k: int = 0) -> Dict[str, torch.Tensor]:
    """All chunks concatenated: image_ids (N,), tokens (N, K, L, C) fp16,
    objectness (N, K), area (N, K), global (N, L, C). top_k > 0 keeps only the
    top_k masks of every image (the cache stores them sorted by objectness)."""
    paths = sorted(glob.glob(os.path.join(cache_dir, "chunk_*.pt")))
    if not paths:
        raise FileNotFoundError(f"No chunk_*.pt in {cache_dir!r}.")
    parts = {k: [] for k in ("image_ids", "tokens", "objectness", "area", "global")}
    for p in paths:
        c = torch.load(p, map_location="cpu", weights_only=True)
        if top_k > 0:
            if top_k > c["tokens"].shape[1]:
                raise ValueError(f"top_k {top_k} > the {c['tokens'].shape[1]} masks cached per image.")
            for k in ("tokens", "objectness", "area"):
                c[k] = c[k][:, :top_k].contiguous()
        for k in parts:
            parts[k].append(c[k])
    out = {k: torch.cat(v) for k, v in parts.items()}
    order = out["image_ids"].argsort()
    if not torch.equal(order, torch.arange(order.numel())):
        out = {k: v[order] for k, v in out.items()}
    if out["image_ids"].unique().numel() != out["image_ids"].numel():
        raise ValueError(f"{cache_dir!r}: duplicate image ids across chunks.")
    return out
