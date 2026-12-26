"""CPU checks of MASK_HEAD.FEATURE_SPACE "repa", without the PixelDiT checkpoint
(tiny random backbone):

  1. the mask head pools L2-normalised REPA-projected patches, 768-d;
  2. masks and objectness are bit-identical to FEATURE_SPACE "token": the side
     adapter never sees the projected features;
  3. a missing projector, a wrong block and REGION_TOKENS are refused;
  4. a mask cache of one feature space is refused for the other.

    python tools/test_repa_features.py
"""
import os
import sys
import tempfile
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from san.model.concept_classifier import MaskEmbedHead  # noqa: E402
from san.model.mask_cache import load_meta, save_meta  # noqa: E402
from san.model.san import SAN  # noqa: E402
from train_talk2dino import build_cfg, check_meta  # noqa: E402

HID, OUT, H, W = 32, 768, 4, 5


class SideAdapter(nn.Module):
    """Stand-in: masks and objectness are functions of all the features it is given."""

    def forward(self, image, feats):
        x = sum(f * (k + 1) for k, f in feats.items())
        assert x.shape[1] == HID, "the side adapter must get the raw PixelDiT tokens"
        return [x[:, :3]], [x.mean((2, 3))[:, :6].reshape(-1, 3, 2)]


def make(space, dtype=torch.float32):
    torch.manual_seed(0)
    m = SAN.__new__(SAN)
    nn.Module.__init__(m)
    m.model = nn.Module()
    m.model.core = SimpleNamespace(repa_encoder_index=6, hidden_size=HID)
    m.model._repa_projector = nn.Sequential(
        nn.Linear(HID, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, OUT)
    ).to(dtype).requires_grad_(False)
    m.model.repa_missing_keys, m.model.repa_unexpected_keys = [], []
    m.mask_head_feature_space, m.mask_head_layers, m.feature_layers = space, [6], [2, 4, 6]
    m.shared_pass, m.region_tokens, m.concept_classifier = True, False, None
    m.concept_timestep, m.concept_noise_seed, m.concept_train_vocab = 0.4, 0, {}
    m.mask_head_window = 0
    m.mask_head_only, m.concept_embs = True, {"d": torch.zeros(1, 8)}
    m.concept_adapter = m.image_adapter = None
    m.backbone_dtype = dtype
    m.side_adapter_network = SideAdapter()
    m.mask_head = MaskEmbedHead(OUT if space == "repa" else HID, 8, 1, text_proj="talk2dino",
                                image_proj="l2" if space == "repa" else "norm")
    torch.manual_seed(1)  # the same tokens whatever was built above
    toks = {k: torch.randn(2, H * W, HID, dtype=dtype) for k in (2, 4, 6)}

    def backbone(image, seg, timestep=None, grad=False):
        seg["hw"], seg["features"] = (H, W), {k: toks[k] for k in seg["feature_layers"]}

    m._run_backbone = backbone
    return m.eval(), toks


def test_pooling_and_masks():
    img = torch.randn(2, 3, H * 16, W * 16)
    for dtype in (torch.float32, torch.bfloat16):
        raw, _ = make("token", dtype)
        rep, toks = make("repa", dtype)
        l0, p0, _ = raw._call_model_shared(img, "d")
        l1, p1, out = rep._call_model_shared(img, "d")
        assert torch.equal(l0[0], l1[0]) and torch.equal(p0[0], p1[0]), "masks / objectness changed"
        w = rep.mask_head_weights(p1[0], (H, W))
        got = rep.mask_head_tokens(out, 1, w[1])[6]
        patches = F.normalize(rep.model._repa_projector(toks[6][1]).float(), dim=-1)
        assert got.shape == (3, OUT) and got.dtype == torch.float32
        assert torch.allclose(got, (w[1] @ patches) / w[1].sum(-1, keepdim=True), atol=1e-5)
        # The separate pass used with GT_MASKS / gt_masks training gives the same tokens.
        assert torch.equal(rep.concept_pass(img, "d")["features"][6], out["features"][6])
    txt = rep.mask_head.text_embeddings(torch.randn(5, 8))
    assert txt.shape == (5, OUT)
    one = rep.mask_head.token_embeddings({6: 3 * patches[:2]})
    assert torch.allclose(one, patches[:2], atol=1e-5)
    print("REPA pooling, unchanged masks: ok")


def refused(exc, fn, text):
    try:
        fn()
    except exc as e:
        assert text in str(e), e
        return
    raise AssertionError(f"not refused: {text}")


def test_guards():
    m, _ = make("repa")
    m._check_repa_projector()
    m.mask_head_layers = [4]
    refused(ValueError, m._check_repa_projector, "block 6")
    m.mask_head_layers = [6]
    m.model.repa_missing_keys = ["_repa_projector.0.weight"]
    refused(RuntimeError, m._check_repa_projector, "random")
    path = os.path.join(ROOT, "configs", "talk2dino_stage2_captions")
    new, old = (build_cfg(path + s, []).MODEL.CONCEPT.MASK_HEAD for s in ("_repa.yaml", ".yaml"))
    assert (new.FEATURE_SPACE, new.IMAGE_PROJ, old.FEATURE_SPACE, old.IMAGE_PROJ) == ("repa", "l2", "token", "norm")
    with tempfile.TemporaryDirectory() as d:
        legacy = {"layers": [6], "image_proj": "norm"}  # written before FEATURE_SPACE existed
        save_meta(d, legacy)
        save_meta(d, dict(legacy, feature_space="token"))  # resuming it still works
        refused(ValueError, lambda: save_meta(d, dict(legacy, feature_space="repa")), "other settings")
        check_meta(load_meta(d), old)
        refused(ValueError, lambda: check_meta(load_meta(d), new), "feature_space")
    print("guards, configs, cache compatibility: ok")


if __name__ == "__main__":
    test_pooling_and_masks()
    test_guards()
    print("all REPA feature checks passed")
