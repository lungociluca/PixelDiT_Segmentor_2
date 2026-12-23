"""Precomputed text embeddings, so that no text encoder sits on the GPU while
training or evaluating.

Three caches. The first two are written by tools/precompute_text_embeddings.py:

  class cache  (MODEL.CONCEPT.MASK_HEAD.TEXT_CACHE): CLIP sentence embeddings of
               every class-name variant in its prompt(s) ("A picture of a cat"),
               per dataset vocabulary (+ the TEXT_ANCHOR_VOCAB file, if any).
  prompt cache (MODEL.PIXELDIT.PROMPT_CACHE): the Gemma encoding of the prompt
               that conditions every PixelDiT pass (MODEL.PIXELDIT.CONDITION).
  caption cache (tools/precompute_caption_embeddings.py): CLIP sentence
               embeddings of image captions (COCO Captions), for the stage-2
               Talk2DINO training (tools/train_talk2dino.py).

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


def load_clip_text_encoder(clip_model: str, clip_pretrained: str, device):
    """(encode(prompts) -> (N, D) raw CLIP sentence embeddings, the CLIP model)."""
    import open_clip

    # OpenAI CLIP uses QuickGELU. open_clip 2.16 (requirements.txt) builds "openai"
    # weights with it anyway; newer versions build "ViT-B-16" with GELU unless forced.
    model, _, _ = open_clip.create_model_and_transforms(
        clip_model, pretrained=clip_pretrained, force_quick_gelu=clip_pretrained.lower() == "openai",
    )
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(clip_model)

    @torch.no_grad()
    def encode(prompts):
        return model.encode_text(tokenizer(prompts).to(device))

    return encode, model


def caption_cache_settings(clip_model: str, clip_pretrained: str) -> dict:
    return {"clip_model": str(clip_model), "clip_pretrained": str(clip_pretrained)}


def save_caption_cache(path: str, settings: dict, image_ids: torch.Tensor, caption_ids: torch.Tensor,
                       embs: torch.Tensor) -> None:
    """(N,) image ids, (N,) caption ids and (N, D) raw CLIP embeddings (stored fp16)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(
        {
            "version": CACHE_VERSION,
            "settings": settings,
            "image_ids": image_ids.long().cpu(),
            "caption_ids": caption_ids.long().cpu(),
            "embs": embs.detach().half().cpu(),
        },
        path,
    )


def load_caption_cache(path: str, settings: Optional[dict] = None) -> dict:
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Caption cache {path!r} not found. Build it with tools/precompute_caption_embeddings.py."
        )
    cache = _load(path)
    if cache.get("version") != CACHE_VERSION:
        raise ValueError(f"{path!r}: cache version {cache.get('version')} != {CACHE_VERSION}.")
    if settings is not None and cache.get("settings") != settings:
        raise ValueError(
            f"{path!r} was made with {cache.get('settings')}, the config asks for {settings} "
            "(MODEL.CONCEPT.MASK_HEAD.CLIP_MODEL / CLIP_PRETRAINED must match the class prompts)."
        )
    return cache
