"""Stage 2, step 2: cache what the mask head embeds for every mask of the
caption-training images, with the stage-1 masks and the frozen PixelDiT.

For every image of a COCO captions file (resized as at test time:
INPUT.MIN_SIZE_TEST / MAX_SIZE_TEST), one forward pass of the stage-2 model in
evaluation mode (same noise level, same fixed evaluation noise, same mask
weights as inference) gives the side adapter's masks and objectness and the
PixelDiT tokens at MODEL.CONCEPT.MASK_HEAD.LAYERS. The K masks with the highest
objectness are kept, and SAN.mask_head_tokens (the exact inference path) turns
them into one vector per mask and layer. See san/model/mask_cache.py for the
layout.

    python tools/cache_mask_embeddings.py \\
        --config-file configs/talk2dino_stage2_captions.yaml \\
        --captions datasets/coco/annotations/captions_train2017.json \\
        --image-root datasets/coco/train2017 \\
        --out mask_cache/coco_train2017_stage1 \\
        MODEL.WEIGHTS output_talk2dino_stage1/model_final.pth

Needs the class-prompt cache of the config (MASK_HEAD.TEXT_CACHE; the model
loads it when it is built), see tools/precompute_text_embeddings.py.
Resumable (finished chunks are skipped) and shardable over GPUs / machines:
    CUDA_VISIBLE_DEVICES=k python tools/cache_mask_embeddings.py ... --shard-id k --num-shards N
Size: 118k images x K=20 masks x 1 layer x 1536 x fp16 ~ 7.3 GB (768-d, half of it,
with MASK_HEAD.FEATURE_SPACE "repa").
"""
import argparse
import json
import logging
import os
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detectron2.checkpoint import DetectionCheckpointer  # noqa: E402
from detectron2.config import get_cfg  # noqa: E402
from detectron2.data import detection_utils as utils  # noqa: E402
from detectron2.data import transforms as T  # noqa: E402
from detectron2.modeling import build_model  # noqa: E402
from detectron2.projects.deeplab import add_deeplab_config  # noqa: E402

import san  # noqa: E402,F401  (registers the datasets and the SAN meta-architecture)
from san import add_san_config  # noqa: E402
from san.model.mask_cache import CHUNK, chunk_path, save_chunk, save_meta  # noqa: E402

logger = logging.getLogger("cache_mask_embeddings")


def build_cfg(args):
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_san_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    return cfg


def check_cfg(cfg):
    c = cfg.MODEL.CONCEPT
    if not (c.ENABLED and c.MASK_HEAD.ENABLED and c.MASK_HEAD.ONLY):
        raise ValueError("Needs MODEL.CONCEPT.ENABLED, MASK_HEAD.ENABLED and MASK_HEAD.ONLY (the stage-2 config).")
    if c.MASK_HEAD.IMAGE_PROJ not in ("norm", "l2", "none"):
        # With "mlp" the image side trains too; its cached input (the pooled tokens)
        # would still be valid, but the setup is not Talk2DINO's.
        logger.warning(f"MASK_HEAD.IMAGE_PROJ {c.MASK_HEAD.IMAGE_PROJ!r}: the image MLP will be trained on captions too.")
    if c.GT_MASKS or c.IMAGE_LORA.ENABLED:
        raise ValueError("Caching needs predicted masks (GT_MASKS False) and no IMAGE_LORA.")
    if not cfg.MODEL.WEIGHTS:
        raise ValueError("Set MODEL.WEIGHTS to the stage-1 checkpoint (class-agnostic masks).")


class CaptionImages(torch.utils.data.Dataset):
    """Images of a COCO captions file, loaded and resized like the test mapper."""

    def __init__(self, cfg, image_ids, files):
        self.image_ids, self.files = image_ids, files
        self.fmt = cfg.INPUT.FORMAT
        self.aug = T.ResizeShortestEdge(cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TEST, "choice")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, k):
        img = utils.read_image(self.files[k], format=self.fmt)
        img = self.aug.get_transform(img).apply_image(img)
        return self.image_ids[k], torch.as_tensor(img.transpose(2, 0, 1).copy())


def read_images(captions, image_root):
    with open(captions, encoding="utf-8") as f:
        images = json.load(f)["images"]
    images = sorted(images, key=lambda x: x["id"])
    return [x["id"] for x in images], [os.path.join(image_root, x["file_name"]) for x in images]


@torch.no_grad()
def encode_image(model, image, dataset_name, top_k):
    """One image (3, H, W) uint8 -> the cache row of mask_cache.save_chunk."""
    from detectron2.structures import ImageList

    x = image.to(model.device).float() / 255.0 * 2 - 1
    images = ImageList.from_tensors([x], model.size_divisibility, pad_value=-1.0)
    mask_logits, mask_preds, concept_out = model.call_model(images.tensor, dataset_name)
    if concept_out is None or not (concept_out.get("features") or concept_out.get("block_inputs")):
        raise RuntimeError("The forward pass returned no mask-head features; check the config.")
    hw = concept_out["hw"]
    weights = model.mask_head_weights(mask_preds[-1], hw)[0]                          # (Q, P)
    objectness = F.softmax(mask_logits[-1][0].float(), dim=-1)[:, :-1].sum(-1)       # (Q,)
    k = min(top_k, objectness.numel())
    obj, idx = objectness.topk(k)
    tokens = model.mask_head_tokens(concept_out, 0, weights[idx], query_idx=idx)
    layers = sorted(tokens)
    whole = torch.ones(1, weights.shape[1], device=weights.device)
    glob = model.mask_head_tokens(concept_out, 0, whole)
    return {
        "tokens": torch.stack([tokens[l].float() for l in layers], dim=1).cpu(),     # (K, L, C)
        "objectness": obj.float().cpu(),
        "area": weights[idx].float().mean(-1).cpu(),
        "global": torch.stack([glob[l][0].float() for l in layers]).cpu(),           # (L, C)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--captions", required=True, help="COCO captions json; its 'images' are cached")
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--out", required=True, help="cache directory")
    parser.add_argument("--top-k", type=int, default=20, help="masks kept per image, by objectness")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="only the first N images (quick test)")
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="config overrides (KEY VALUE ...)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = build_cfg(args)
    check_cfg(cfg)

    image_ids, files = read_images(args.captions, args.image_root)
    if args.limit:
        image_ids, files = image_ids[: args.limit], files[: args.limit]
    c = cfg.MODEL.CONCEPT
    save_meta(args.out, {
        "layers": sorted(int(k) for k in c.MASK_HEAD.LAYERS),
        "image_proj": c.MASK_HEAD.IMAGE_PROJ,
        "feature_space": c.MASK_HEAD.FEATURE_SPACE,
        "window": [int(c.MASK_HEAD.WINDOW), int(c.MASK_HEAD.WINDOW_STRIDE)] if c.MASK_HEAD.WINDOW > 0 else [0, 0],
        "prenormed": not c.REGION_TOKENS.ENABLED,
        "region_tokens": bool(c.REGION_TOKENS.ENABLED),
        "timestep": float(c.TIMESTEP),
        "noise_seed": int(c.NOISE_SEED),
        "shared_pass": bool(c.SHARED_PASS),
        "pixeldit_condition": cfg.MODEL.PIXELDIT.CONDITION,
        "min_size_test": int(cfg.INPUT.MIN_SIZE_TEST),
        "top_k": int(args.top_k),
        "weights": os.path.abspath(cfg.MODEL.WEIGHTS),
        "captions": os.path.abspath(args.captions),
        "num_images": len(image_ids),
    })

    chunks = [
        i for i in range((len(image_ids) + CHUNK - 1) // CHUNK)
        if i % args.num_shards == args.shard_id and not os.path.isfile(chunk_path(args.out, i))
    ]
    logger.info(f"{len(image_ids)} images, {len(chunks)} chunks of {CHUNK} left for shard {args.shard_id}")
    if not chunks:
        return

    model = build_model(cfg)
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    model.eval()
    dataset_name = cfg.DATASETS.TRAIN[0]

    for n, ci in enumerate(chunks):
        sl = slice(ci * CHUNK, (ci + 1) * CHUNK)
        loader = torch.utils.data.DataLoader(
            CaptionImages(cfg, image_ids[sl], files[sl]),
            batch_size=None, num_workers=args.num_workers, pin_memory=True,
        )
        rows = []
        for image_id, image in loader:
            row = encode_image(model, image, dataset_name, args.top_k)
            row["image_id"] = image_id
            rows.append(row)
        save_chunk(args.out, ci, rows)
        logger.info(f"chunk {ci} done ({n + 1} / {len(chunks)} of this shard)")


if __name__ == "__main__":
    main()
