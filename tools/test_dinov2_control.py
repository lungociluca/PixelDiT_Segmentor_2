"""CPU checks of MASK_HEAD.FEATURE_SPACE "dinov2" (random DINOv2 weights, no download):
the tokens equal a direct DINOv2 pass, the 1024 windows equal Talk2DINO's 448 / 224
sliding windows, and Talk2DINO's psi keeps its function in this repo's mask head.

    python tools/test_dinov2_control.py [Talk2DINO/weights/vitb_mlp_infonce.pth]
"""
import os
import sys

import timm
import torch
import torch.nn.functional as F
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from make_talk2dino_checkpoint import KEYS, merge  # noqa: E402
from san.model.concept_classifier import MaskEmbedHead  # noqa: E402
from san.model.san import SAN  # noqa: E402

torch.manual_seed(0)
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
dino = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=False, num_classes=0,
                         dynamic_img_size=True, depth=1).eval()
m = SAN.__new__(SAN)
nn.Module.__init__(m)
m.__dict__["_dinov2"] = dino
m.mask_head_dinov2_size, m.mask_head_layers, m.mask_head_feature_space = 448, [6], "dinov2"
m.size_divisibility, m.mask_head_window, m.mask_head_window_stride = 16, 1024, 512
m.mask_head = MaskEmbedHead(768, 512, 1, text_proj="talk2dino", image_proj="l2")


def direct(img):
    x = F.interpolate(img, size=(448, 448), mode="bilinear", align_corners=False, antialias=True)
    t = dino.forward_features(((x + 1) / 2 - MEAN) / STD)[:, 5:]
    assert t.shape[1:] == (32 * 32, 768)
    t = F.interpolate(t.transpose(1, 2).reshape(-1, 768, 32, 32), size=(64, 64), mode="bilinear", align_corners=False)
    return t.flatten(2).transpose(1, 2)


with torch.no_grad():
    img = torch.rand(1, 3, 1024, 1536) * 2 - 1
    sq = img[..., :1024]
    assert torch.allclose(m._mask_head_features({}, sq, (64, 64))[6], direct(sq), atol=1e-4)
    assert m.dinov2_tokens(img, (64, 96)).shape == (1, 64 * 96, 768)
    print("DINOv2 tokens, clean normalised image, patch grid: ok")
    noisy = torch.full_like(img, float("nan"))            # the noised image must not be used
    got = m._window_features(noisy, img)[6].reshape(64, 96, 768)
    a, b = (F.normalize(direct(img[..., s:s + 1024]), dim=-1).reshape(64, 64, 768) for s in (0, 512))
    want = torch.cat([a[:, :32], (a[:, 32:] + b[:, :32]) / 2, b[:, 32:]], 1)
    assert torch.allclose(got, want, atol=1e-4)
    print("448 windows with stride 224: ok")
    psi = {k: torch.randn(s) for k, s in zip(KEYS, ((768, 512), (768,), (768, 768), (768,)))}
    if len(sys.argv) > 1:
        psi = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    sd = merge({"side.w": torch.ones(1), "mask_head.old": torch.ones(1)}, psi)
    assert "side.w" in sd and "mask_head.old" not in sd
    m.mask_head.load_state_dict({k[10:]: v for k, v in sd.items() if k.startswith("mask_head.")})
    t = torch.randn(4, 512) * 0.4
    x = t @ psi["linear_layer.weight"].float().t() + psi["linear_layer.bias"].float()
    x = x.tanh() @ psi["hidden_layers.0.weight"].float().t() + psi["hidden_layers.0.bias"].float()
    assert torch.allclose(m.mask_head.text_embeddings(t), F.normalize(x, dim=-1), atol=1e-5)
    print("Talk2DINO psi in the mask head: ok")
print("all DINOv2 control checks passed")
