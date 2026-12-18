"""Precompute the CLIP embeddings of every caption of MODEL.CONCEPT.CAPTIONS.DATASET
into MODEL.CONCEPT.CAPTIONS.CACHE, so that CLIP is not loaded while training.

The captions go through the same text encoder as the class names
(MASK_HEAD.CLIP_MODEL / CLIP_PRETRAINED, open_clip encode_text: the EOT token
after the text projection, unnormalised, truncated to 77 tokens), as Talk2DINO
encodes its captions. Stored float16, by caption (annotation) id. About 0.6 GB
for the 591k COCO train2017 captions.

    python tools/precompute_caption_embeddings.py \
        --config-file configs/san_pixeldit_6blocks_region_learned_bias_joint_246_talk2dino_noimgproj_infonce_captions.yaml
"""
import argparse
import json
import logging
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detectron2.config import get_cfg  # noqa: E402
from detectron2.data import MetadataCatalog  # noqa: E402
from detectron2.projects.deeplab import add_deeplab_config  # noqa: E402

import san  # noqa: E402,F401  (registers the datasets)
from san import add_san_config  # noqa: E402
from san.model.text_cache import caption_cache_settings, save_caption_cache  # noqa: E402

logger = logging.getLogger("precompute_caption_embeddings")


def build_cfg(args):
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_san_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    return cfg


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="config overrides (KEY VALUE ...)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = build_cfg(args)
    cap, mh = cfg.MODEL.CONCEPT.CAPTIONS, cfg.MODEL.CONCEPT.MASK_HEAD
    if not cap.CACHE:
        raise ValueError("MODEL.CONCEPT.CAPTIONS.CACHE is empty.")

    ann_file = MetadataCatalog.get(cap.DATASET).ann_file
    if not os.path.isfile(ann_file):
        raise FileNotFoundError(
            f"{ann_file!r} (captions of {cap.DATASET}) not found. Set DETECTRON2_DATASETS to the folder "
            "that holds coco/ and coco_caps/, or COCO_CAPTIONS_DIR to the captions folder."
        )
    with open(ann_file) as f:
        anns = json.load(f)["annotations"]
    ids = torch.tensor([int(a["id"]) for a in anns], dtype=torch.long)
    texts = [" ".join(a["caption"].split()) for a in anns]  # collapse newlines / repeated spaces
    logger.info(f"{len(texts)} captions from {ann_file}")

    import open_clip

    logger.info(f"Loading CLIP {mh.CLIP_MODEL} / {mh.CLIP_PRETRAINED} on {args.device}")
    # Same construction as tools/precompute_text_embeddings.py (QuickGELU for OpenAI weights).
    model, _, _ = open_clip.create_model_and_transforms(
        mh.CLIP_MODEL, pretrained=mh.CLIP_PRETRAINED,
        force_quick_gelu=mh.CLIP_PRETRAINED.lower() == "openai",
    )
    model = model.to(args.device).eval()
    tokenizer = open_clip.get_tokenizer(mh.CLIP_MODEL)

    out = []
    t0 = time.time()
    for i in range(0, len(texts), args.batch_size):
        tokens = tokenizer(texts[i:i + args.batch_size]).to(args.device)
        out.append(model.encode_text(tokens).float().cpu())
        if (i // args.batch_size) % 50 == 0:
            logger.info(f"  {i + tokens.shape[0]}/{len(texts)} ({time.time() - t0:.0f}s)")
    embs = torch.cat(out)
    save_caption_cache(cap.CACHE, caption_cache_settings(mh.CLIP_MODEL, mh.CLIP_PRETRAINED), ann_file, ids, embs)
    logger.info(f"Wrote {cap.CACHE}: {tuple(embs.shape)} float16, mean norm {embs.norm(dim=-1).mean():.2f}")


if __name__ == "__main__":
    main()
