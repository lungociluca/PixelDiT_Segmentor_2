import copy
import logging

import numpy as np
import torch

from detectron2.config import configurable
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T

__all__ = ["CaptionDatasetMapper"]


class CaptionDatasetMapper:
    """Image-caption pairs for MODEL.CONCEPT.CAPTIONS training.

    Reads the image, resizes its shorter side to `image_size` and crops a square
    of that size ("center", as Talk2DINO's resize + center crop, or "random"),
    and picks one of the image's captions at random. Returns
    {"image": (3, S, S) uint8, "caption_id", "image_id", "height", "width"}; the
    model looks the caption's CLIP embedding up by caption_id."""

    @configurable
    def __init__(self, *, image_size: int, crop: str, image_format: str):
        if crop not in ("center", "random"):
            raise ValueError(f"MODEL.CONCEPT.CAPTIONS.CROP must be 'center' or 'random', got {crop!r}")
        self.image_size = int(image_size)
        self.crop = crop
        self.img_format = image_format
        self.resize = T.ResizeShortestEdge(self.image_size, max_size=10**9, sample_style="choice")
        logging.getLogger(__name__).info(
            f"[CaptionDatasetMapper] shorter side -> {self.image_size}, {crop} crop "
            f"{self.image_size}x{self.image_size}, one random caption per image"
        )

    @classmethod
    def from_config(cls, cfg):
        cap = cfg.MODEL.CONCEPT.CAPTIONS
        return {"image_size": cap.IMAGE_SIZE, "crop": cap.CROP, "image_format": cfg.INPUT.FORMAT}

    def _crop(self, h, w):
        s = self.image_size
        if self.crop == "center":
            y0, x0 = (h - s) // 2, (w - s) // 2
        else:
            y0 = np.random.randint(h - s + 1)
            x0 = np.random.randint(w - s + 1)
        return T.CropTransform(x0, y0, min(s, w), min(s, h))

    def __call__(self, dataset_dict):
        d = copy.deepcopy(dataset_dict)
        image = utils.read_image(d["file_name"], format=self.img_format)
        utils.check_image_size(d, image)
        aug = T.AugInput(image)
        tfm = self.resize(aug)
        image = tfm.apply_image(image)
        image = self._crop(*image.shape[:2]).apply_image(image)
        ids = d["caption_ids"]
        caption_id = ids[np.random.randint(len(ids))]
        return {
            "image": torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1))),
            "caption_id": int(caption_id),
            "image_id": int(d["image_id"]),
            "file_name": d["file_name"],
            "height": image.shape[0],
            "width": image.shape[1],
        }
