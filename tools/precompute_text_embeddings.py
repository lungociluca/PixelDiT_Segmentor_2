"""Precompute the text embeddings a config needs, so that neither CLIP nor Gemma
is loaded while training or evaluating.

  * MODEL.CONCEPT.MASK_HEAD.TEXT_CACHE (with MASK_HEAD.TEXT_ENCODER "clip"):
    CLIP sentence embeddings (encode_text) of every class-name variant of every
    DATASETS.TRAIN / DATASETS.TEST vocabulary in CONCEPT.TEMPLATE(S), e.g.
    "A picture of a cat", plus MASK_HEAD.TEXT_ANCHOR_VOCAB if set. Vocabularies
    already in the file (same settings) are kept, so evaluating on more datasets
    only needs another run with those DATASETS.TEST.
  * MODEL.PIXELDIT.PROMPT_CACHE: Gemma's encoding of the prompt every PixelDiT
    pass is conditioned on (MODEL.PIXELDIT.CONDITION: the default prompt, or
    the empty prompt "").

Run it with the config and the overrides you train / evaluate with:

    python tools/precompute_text_embeddings.py \
        --config-file configs/san_pixeldit_6blocks_region_learned_bias_joint_246_talk2dino.yaml
    # more evaluation vocabularies:
    python tools/precompute_text_embeddings.py --config-file <same> \
        DATASETS.TEST "('pcontext_sem_seg_val','ade20k_full_sem_seg_val')"
"""
import argparse
import logging
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detectron2.config import get_cfg  # noqa: E402
from detectron2.projects.deeplab import add_deeplab_config  # noqa: E402

import san  # noqa: E402,F401  (registers the datasets)
from san import add_san_config  # noqa: E402
from san.model.concept_classifier import encode_concepts_sentence, load_vocabulary  # noqa: E402
from san.model.text_cache import (  # noqa: E402
    anchor_vocab_key,
    class_cache_settings,
    save_class_cache,
    save_prompt_cache,
)

logger = logging.getLogger("precompute_text_embeddings")


def build_cfg(args):
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_san_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    return cfg


@torch.no_grad()
def precompute_classes(cfg, device):
    import open_clip

    from san.model.san import get_dataset_labels

    mh = cfg.MODEL.CONCEPT.MASK_HEAD
    templates = list(cfg.MODEL.CONCEPT.TEMPLATES) or [cfg.MODEL.CONCEPT.TEMPLATE]
    settings = class_cache_settings(
        mh.CLIP_MODEL, mh.CLIP_PRETRAINED, templates, cfg.MODEL.CONCEPT.CLEAN_NAMES, cfg.MODEL.CONCEPT.SPLIT_SYNONYMS
    )
    vocabs = {}
    for name in dict.fromkeys(list(cfg.DATASETS.TRAIN) + list(cfg.DATASETS.TEST)):
        vocabs[name] = get_dataset_labels(name)
    if mh.TEXT_ANCHOR_VOCAB:
        vocabs[anchor_vocab_key(mh.TEXT_ANCHOR_VOCAB)] = load_vocabulary(mh.TEXT_ANCHOR_VOCAB)

    logger.info(f"Loading CLIP {mh.CLIP_MODEL} / {mh.CLIP_PRETRAINED} on {device}")
    # OpenAI CLIP uses QuickGELU. open_clip 2.16 (requirements.txt) builds "openai"
    # weights with it anyway; newer versions build "ViT-B-16" with GELU unless forced.
    model, _, _ = open_clip.create_model_and_transforms(
        mh.CLIP_MODEL, pretrained=mh.CLIP_PRETRAINED,
        force_quick_gelu=mh.CLIP_PRETRAINED.lower() == "openai",
    )
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(mh.CLIP_MODEL)

    def encode(prompts):
        return model.encode_text(tokenizer(prompts).to(device))

    out = {}
    for key, names in vocabs.items():
        embs, variant_class = encode_concepts_sentence(
            encode, names, template=templates,
            clean_names=cfg.MODEL.CONCEPT.CLEAN_NAMES, split_synonyms=cfg.MODEL.CONCEPT.SPLIT_SYNONYMS,
        )
        out[key] = (names, embs, variant_class)
        logger.info(f"  {key}: {len(names)} classes, {embs.shape[0]} variants, dim {embs.shape[1]}")
    cache = save_class_cache(mh.TEXT_CACHE, settings, out, merge=True)
    logger.info(f"Wrote {mh.TEXT_CACHE} ({sorted(cache['vocab'])}), templates {templates}")


@torch.no_grad()
def precompute_prompt(cfg, device):
    from t2i.diffusion.model.builder import get_tokenizer_and_text_encoder

    from san.model.san import encode_condition, pixeldit_condition_prompt, pixeldit_text_encoder_name

    prompt = pixeldit_condition_prompt(cfg.MODEL.PIXELDIT.CONDITION)
    name = pixeldit_text_encoder_name()
    logger.info(f"Loading {name} on {device}")
    tokenizer, text_encoder = get_tokenizer_and_text_encoder(name=name, device=device)
    emb, mask, tokens = encode_condition(tokenizer, text_encoder.eval(), [prompt], device)
    save_prompt_cache(cfg.MODEL.PIXELDIT.PROMPT_CACHE, name, prompt, emb, mask, tokens[0].item())
    logger.info(
        f"Wrote {cfg.MODEL.PIXELDIT.PROMPT_CACHE}: condition {cfg.MODEL.PIXELDIT.CONDITION!r}, "
        f"{tokens[0].item()} prompt tokens, embedding {tuple(emb.shape)}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-classes", action="store_true", help="do not write MASK_HEAD.TEXT_CACHE")
    parser.add_argument("--skip-prompt", action="store_true", help="do not write PIXELDIT.PROMPT_CACHE")
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="config overrides (KEY VALUE ...)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = build_cfg(args)

    did = False
    if not args.skip_classes and cfg.MODEL.CONCEPT.MASK_HEAD.TEXT_ENCODER == "clip":
        if not cfg.MODEL.CONCEPT.MASK_HEAD.TEXT_CACHE:
            raise ValueError("MASK_HEAD.TEXT_ENCODER is 'clip' but MASK_HEAD.TEXT_CACHE is empty.")
        precompute_classes(cfg, args.device)
        did = True
    if not args.skip_prompt and cfg.MODEL.PIXELDIT.PROMPT_CACHE:
        precompute_prompt(cfg, args.device)
        did = True
    if not did:
        logger.info("Nothing to do: the config sets neither TEXT_ENCODER 'clip' + TEXT_CACHE nor PROMPT_CACHE.")


if __name__ == "__main__":
    main()
