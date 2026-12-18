"""COCO Captions as image-caption pairs (MODEL.CONCEPT.CAPTIONS).

Expected layout (DETECTRON2_DATASETS = the folder that holds coco/):
    $DETECTRON2_DATASETS/coco/train2017/          images (shared with COCO-Stuff)
    $DETECTRON2_DATASETS/coco/val2017/
    $DETECTRON2_DATASETS/coco_caps/captions_train2017.json
    $DETECTRON2_DATASETS/coco_caps/captions_val2017.json
coco/coco_caps/ is used instead when that folder exists and coco_caps/ does
not; the environment variable COCO_CAPTIONS_DIR overrides both.

One dataset dict per image: file_name, image_id, height, width and
caption_ids (the annotation ids of its captions); the dataset mapper picks one
caption at random each time the image is loaded. The caption texts are not
kept here: their CLIP embeddings come from the caption cache, by annotation id.

Do not train on coco_2017_val_captions while evaluating on COCO-Stuff: val2017
holds the COCO-Stuff test images.
"""
import json
import logging
import os
from collections import defaultdict

from detectron2.data import DatasetCatalog, MetadataCatalog

logger = logging.getLogger(__name__)


def coco_captions_dir(root: str) -> str:
    env = os.getenv("COCO_CAPTIONS_DIR")
    if env:
        return env
    for cand in (os.path.join(root, "coco_caps"), os.path.join(root, "coco", "coco_caps")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(root, "coco_caps")


def load_coco_captions(ann_file: str, image_root: str):
    if not os.path.isfile(ann_file):
        folder = os.path.dirname(ann_file)
        found = sorted(os.listdir(folder)) if os.path.isdir(folder) else None
        raise FileNotFoundError(
            f"COCO captions file {ann_file!r} not found "
            + (f"(the folder holds {found}). " if found is not None else "(no such folder). ")
            + "Set DETECTRON2_DATASETS to the folder that holds coco/ and coco_caps/, "
            "or COCO_CAPTIONS_DIR to the captions folder."
        )
    with open(ann_file) as f:
        data = json.load(f)
    caps = defaultdict(list)
    for ann in data["annotations"]:
        caps[ann["image_id"]].append(int(ann["id"]))
    dicts = []
    for img in data["images"]:
        ids = caps.get(img["id"])
        if not ids:
            continue
        dicts.append(
            {
                "file_name": os.path.join(image_root, img["file_name"]),
                "image_id": int(img["id"]),
                "height": int(img["height"]),
                "width": int(img["width"]),
                "caption_ids": sorted(ids),
            }
        )
    if dicts and not os.path.isfile(dicts[0]["file_name"]):
        raise FileNotFoundError(
            f"{ann_file!r} refers to images such as {dicts[0]['file_name']!r}, which does not exist. "
            f"Check that {image_root!r} holds the images of this captions file."
        )
    n_caps = sum(len(d["caption_ids"]) for d in dicts)
    logger.info(f"Loaded {len(dicts)} images / {n_caps} captions from {ann_file}")
    return dicts


def register_all_coco_captions(root: str):
    cap_dir = coco_captions_dir(root)
    for split in ("train", "val"):
        name = f"coco_2017_{split}_captions"
        ann_file = os.path.join(cap_dir, f"captions_{split}2017.json")
        image_root = os.path.join(root, "coco", f"{split}2017")
        DatasetCatalog.register(name, lambda a=ann_file, i=image_root: load_coco_captions(a, i))
        MetadataCatalog.get(name).set(ann_file=ann_file, image_root=image_root, evaluator_type="captions")


_root = os.getenv("DETECTRON2_DATASETS", "datasets")
register_all_coco_captions(_root)
