"""Stage 2, step 1: CLIP sentence embeddings of the training captions.

Encodes every caption of a COCO-style captions file (captions_train2017.json)
with the frozen CLIP text encoder of the mask head (MODEL.CONCEPT.MASK_HEAD.
CLIP_MODEL / CLIP_PRETRAINED, the same encoder as the class prompts), and stores
the raw embeddings (psi is applied to raw CLIP embeddings, as in Talk2DINO).

    python tools/precompute_caption_embeddings.py \\
        --config-file configs/talk2dino_stage2_captions.yaml \\
        --captions datasets/coco/annotations/captions_train2017.json \\
        --out text_cache/clip_vitb16_coco_captions_train2017.pt

About 590k captions; a few minutes on a GPU. Output ~0.6 GB (fp16).
"""
import argparse
import json
import logging
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detectron2.config import get_cfg  # noqa: E402
from detectron2.projects.deeplab import add_deeplab_config  # noqa: E402

from san.config import add_san_config  # noqa: E402
from san.model.text_cache import (  # noqa: E402
    caption_cache_settings,
    load_clip_text_encoder,
    save_caption_cache,
)

logger = logging.getLogger("precompute_caption_embeddings")


def read_captions(path):
    """(image ids, caption ids, captions) of a COCO captions file, sorted by
    image id then caption id (the order the cache is stored in)."""
    with open(path, encoding="utf-8") as f:
        anns = json.load(f)["annotations"]
    anns = sorted(anns, key=lambda a: (a["image_id"], a["id"]))
    return (
        [a["image_id"] for a in anns],
        [a["id"] for a in anns],
        [" ".join(a["caption"].strip().split()) for a in anns],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--captions", required=True, help="COCO captions json (captions_train2017.json)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="config overrides (KEY VALUE ...)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_san_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    mh = cfg.MODEL.CONCEPT.MASK_HEAD

    image_ids, caption_ids, captions = read_captions(args.captions)
    logger.info(f"{len(captions)} captions of {len(set(image_ids))} images from {args.captions}")
    logger.info(f"Loading CLIP {mh.CLIP_MODEL} / {mh.CLIP_PRETRAINED} on {args.device}")
    encode, _ = load_clip_text_encoder(mh.CLIP_MODEL, mh.CLIP_PRETRAINED, args.device)

    out = []
    for i in range(0, len(captions), args.batch_size):
        # The CLIP tokenizer truncates at its context length (77 tokens).
        out.append(encode(captions[i:i + args.batch_size]).float().cpu())
        if (i // args.batch_size) % 50 == 0:
            logger.info(f"  {min(i + args.batch_size, len(captions))} / {len(captions)}")
    embs = torch.cat(out)
    save_caption_cache(
        args.out,
        caption_cache_settings(mh.CLIP_MODEL, mh.CLIP_PRETRAINED),
        torch.tensor(image_ids),
        torch.tensor(caption_ids),
        embs,
    )
    logger.info(f"Wrote {args.out}: {tuple(embs.shape)}")


if __name__ == "__main__":
    main()
