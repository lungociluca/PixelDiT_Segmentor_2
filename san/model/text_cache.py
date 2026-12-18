"""Precomputed text embeddings, so that no text encoder sits on the GPU while
training or evaluating.

Two caches, both written by tools/precompute_text_embeddings.py:

  class cache  (MODEL.CONCEPT.MASK_HEAD.TEXT_CACHE): CLIP sentence embeddings of
               every class-name variant in its prompt(s) ("A picture of a cat"),
               per dataset vocabulary (+ the TEXT_ANCHOR_VOCAB file, if any).
  prompt cache (MODEL.PIXELDIT.PROMPT_CACHE): the Gemma encoding of the prompt
               that conditions every PixelDiT pass (MODEL.PIXELDIT.CONDITION).

Each cache records the settings it was made with; loading checks them against
the config and fails with the command that rebuilds the cache.
"""
import os
from typing import Dict, List, Optional, Tuple

import torch

CACHE_VERSION = 1
REBUILD_HINT = (
    "Rebuild it with: python tools/precompute_text_embeddings.py --config-file <your config> "
    "[same overrides as for training/evaluation]"
)


def anchor_vocab_key(path: str) -> str:
    """Cache key of a MASK_HEAD.TEXT_ANCHOR_VOCAB file."""
    return "file:" + os.path.normpath(path)


def class_cache_settings(clip_model: str, clip_pretrained: str, templates: List[str],
                         clean_names: bool, split_synonyms: bool) -> dict:
    """Everything the class embeddings depend on, besides the names themselves."""
    return {
        "clip_model": str(clip_model),
        "clip_pretrained": str(clip_pretrained),
        "templates": [str(t) for t in templates],
        "clean_names": bool(clean_names),
        "split_synonyms": bool(split_synonyms),
    }


def _load(path: str) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def save_class_cache(path: str, settings: dict, vocabs: Dict[str, Tuple[List[str], torch.Tensor, torch.Tensor]],
                     merge: bool = True) -> dict:
    """Write {key: (names, (N, D) embeddings, (N,) variant class)} to `path`.
    merge: keep the vocabularies already in an existing cache made with the same
    settings (those in `vocabs` replace theirs). Returns the cache written."""
    cache = {"version": CACHE_VERSION, "settings": settings, "vocab": {}}
    if merge and os.path.isfile(path):
        old = _load(path)
        if old.get("version") == CACHE_VERSION and old.get("settings") == settings:
            cache["vocab"].update(old["vocab"])
    for key, (names, embs, variant_class) in vocabs.items():
        cache["vocab"][key] = {
            "names": list(names),
            "embs": embs.detach().float().cpu(),
            "variant_class": variant_class.detach().long().cpu(),
        }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(cache, path)
    return cache


def load_class_cache(path: str, settings: dict, required: Dict[str, List[str]]
                     ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """{key: ((N, D) embeddings, (N,) variant class)} for every key of `required`
    ({key: the class names it must hold, in order}). Fails when the file is
    missing, was made with other settings, or lacks / disagrees on a vocabulary."""
    if not path:
        raise ValueError("MODEL.CONCEPT.MASK_HEAD.TEXT_CACHE is empty. " + REBUILD_HINT)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Text-embedding cache {path!r} not found. " + REBUILD_HINT)
    cache = _load(path)
    if cache.get("version") != CACHE_VERSION:
        raise ValueError(f"{path!r}: cache version {cache.get('version')} != {CACHE_VERSION}. " + REBUILD_HINT)
    if cache.get("settings") != settings:
        raise ValueError(
            f"{path!r} was made with {cache.get('settings')}, the config asks for {settings}. " + REBUILD_HINT
        )
    out = {}
    for key, names in required.items():
        entry = cache["vocab"].get(key)
        if entry is None:
            raise KeyError(f"{path!r} has no embeddings for {key!r}. " + REBUILD_HINT)
        if list(entry["names"]) != list(names):
            raise ValueError(f"{path!r}: the class names of {key!r} changed since it was made. " + REBUILD_HINT)
        out[key] = (entry["embs"], entry["variant_class"])
    return out


CAPTION_REBUILD_HINT = (
    "Rebuild it with: python tools/precompute_caption_embeddings.py --config-file <your caption config> "
    "[same overrides as for training]"
)


def caption_cache_settings(clip_model: str, clip_pretrained: str) -> dict:
    """What the caption embeddings must share with the class embeddings."""
    return {"clip_model": str(clip_model), "clip_pretrained": str(clip_pretrained)}


def save_caption_cache(path: str, settings: dict, source: str, ids: torch.Tensor, embs: torch.Tensor) -> None:
    """Caption embeddings (N, D), stored float16, sorted by caption (annotation) id."""
    ids = ids.detach().long().cpu()
    order = ids.argsort()
    ids = ids[order]
    if ids.numel() > 1 and not bool((ids[1:] > ids[:-1]).all()):
        raise ValueError("save_caption_cache: caption ids are not unique.")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(
        {
            "version": CACHE_VERSION,
            "settings": settings,
            "source": str(source),
            "ids": ids,
            "embs": embs.detach()[order].to(torch.float16).cpu(),
        },
        path,
    )


def load_caption_cache(path: str, settings: dict) -> Tuple[torch.Tensor, torch.Tensor, str]:
    """(ids (N,) sorted, embs (N, D) float16, source annotation file) of a caption cache."""
    if not path:
        raise ValueError("MODEL.CONCEPT.CAPTIONS.CACHE is empty. " + CAPTION_REBUILD_HINT)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Caption-embedding cache {path!r} not found. " + CAPTION_REBUILD_HINT)
    cache = _load(path)
    if cache.get("version") != CACHE_VERSION:
        raise ValueError(f"{path!r}: cache version {cache.get('version')} != {CACHE_VERSION}. " + CAPTION_REBUILD_HINT)
    if cache.get("settings") != settings:
        raise ValueError(
            f"{path!r} was encoded with {cache.get('settings')}, but the class names use {settings} "
            "(MASK_HEAD.CLIP_MODEL / CLIP_PRETRAINED): captions and classes must share one text encoder. "
            + CAPTION_REBUILD_HINT
        )
    return cache["ids"], cache["embs"], cache.get("source", "")


def save_prompt_cache(path: str, text_encoder_name: str, prompt: str, emb: torch.Tensor,
                      mask: torch.Tensor, tokens_count: int) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(
        {
            "version": CACHE_VERSION,
            "text_encoder": text_encoder_name,
            "prompt": prompt,
            "emb": emb.detach().float().cpu(),
            "mask": mask.detach().cpu(),
            "tokens_count": int(tokens_count),
        },
        path,
    )


def load_prompt_cache(path: str, text_encoder_name: Optional[str], prompt: str
                      ) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """(emb (1, 1, L, D), mask (1, L), tokens_count) of the cached condition prompt."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Prompt cache {path!r} (MODEL.PIXELDIT.PROMPT_CACHE) not found. " + REBUILD_HINT)
    cache = _load(path)
    if cache.get("version") != CACHE_VERSION:
        raise ValueError(f"{path!r}: cache version {cache.get('version')} != {CACHE_VERSION}. " + REBUILD_HINT)
    if text_encoder_name is not None and cache["text_encoder"] != text_encoder_name:
        raise ValueError(
            f"{path!r} was encoded with {cache['text_encoder']}, PixelDiT uses {text_encoder_name}. " + REBUILD_HINT
        )
    if cache["prompt"] != prompt:
        raise ValueError(
            f"{path!r} holds another prompt than MODEL.PIXELDIT.CONDITION asks for "
            f"({cache['prompt'][:40]!r}... vs {prompt[:40]!r}...). " + REBUILD_HINT
        )
    return cache["emb"], cache["mask"], cache["tokens_count"]
