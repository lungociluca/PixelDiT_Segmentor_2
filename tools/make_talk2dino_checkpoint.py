"""Stage-1 checkpoint + Talk2DINO's released psi (ViT-B) -> a checkpoint for
configs/talk2dino_dinov2_control.yaml. See that file for the commands."""
import argparse
import math
import os

import torch

KEYS = {
    "linear_layer.weight": "text_proj.0.weight",
    "linear_layer.bias": "text_proj.0.bias",
    "hidden_layers.0.weight": "text_proj.2.weight",
    "hidden_layers.0.bias": "text_proj.2.bias",
}


def merge(stage1, psi):
    """stage1: model state dict, psi: Talk2DINO ProjectionLayer state dict."""
    if set(psi) != set(KEYS) or psi["linear_layer.weight"].shape != (768, 512):
        raise ValueError(f"Expected Talk2DINO's vitb_mlp_infonce.pth, got { {k: tuple(v.shape) for k, v in psi.items()} }")
    out = {k: v for k, v in stage1.items() if not k.startswith("mask_head.")}
    out.update({f"mask_head.{new}": psi[old].float() for old, new in KEYS.items()})
    out["mask_head.layer_logits"] = torch.zeros(1)
    out["mask_head.logit_scale"] = torch.tensor(math.log(1 / 0.07))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage1-weights", required=True)
    ap.add_argument("--psi", required=True, help="Talk2DINO/weights/vitb_mlp_infonce.pth")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    ckpt = torch.load(a.stage1_weights, map_location="cpu", weights_only=False)
    psi = torch.load(a.psi, map_location="cpu", weights_only=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    torch.save({"model": merge(ckpt.get("model", ckpt), psi)}, a.output)
    print("Wrote", a.output)
