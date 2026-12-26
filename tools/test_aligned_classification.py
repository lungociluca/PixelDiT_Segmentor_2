"""CPU checks of the Talk2DINO-aligned classification (stand-in backbone):

  1. INFERENCE "argmax": every pixel takes the best class of the mask that owns it,
     whatever the logit scale, where "soft_vote" lets uncertain masks outvote it;
  2. SYNONYM_REDUCE "first" keeps the main name of every class;
  3. WINDOW: windows cover the image, are put back in place, and equal the
     whole-image tokens for a backbone without context.

    python tools/test_aligned_classification.py
"""
import os
import sys

import torch
import torch.nn.functional as F
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from san.model.concept_classifier import MaskEmbedHead, reduce_synonyms  # noqa: E402
from san.model.san import SAN  # noqa: E402


def test_owner_inference():
    # Mask 0 is a confident class-0 region; nine uncertain masks lean to class 1.
    cos = torch.tensor([[0.50, 0.30, 0.10]] + [[0.20, 0.24, 0.20]] * 9)
    obj = torch.tensor([0.95] + [0.60] * 9)
    pred = torch.full((10, 4, 6), 2.0)
    pred[0, :, 3:] = -8.0                      # mask 0 covers the left half only
    want = torch.zeros(4, 6, dtype=torch.long)
    want[:, 3:] = 1
    votes = []
    for scale in (1.0, 14.3, 100.0):
        got = SAN.owner_inference(scale * cos, obj, pred)
        assert got.shape == (3, 4, 6) and torch.equal(got.argmax(0), want), scale
        probs = (scale * cos).softmax(-1) * obj[:, None]
        votes.append(torch.einsum("qc,qhw->chw", probs, pred.sigmoid()).argmax(0))
        assert not torch.equal(votes[-1], want), "the nine uncertain masks outvote the confident one"
    print("argmax inference: owner's class at every logit scale, where the soft vote is outvoted: ok")


def test_first_synonym():
    s = torch.tensor([[0.1, 0.9, 0.3, 0.2, 0.8]])
    vc = torch.tensor([0, 0, 1, 2, 2])
    assert torch.equal(reduce_synonyms(s, vc, 3, "first"), torch.tensor([[0.1, 0.3, 0.2]]))
    assert torch.equal(reduce_synonyms(s, vc, 3, "max"), torch.tensor([[0.9, 0.3, 0.8]]))
    print("first-name class scores: ok")


def test_windows():
    m = SAN.__new__(SAN)
    nn.Module.__init__(m)
    m.size_divisibility, m.mask_head_layers, m.region_tokens = 16, [6], False
    m.mask_head_feature_space, m.concept_timestep = "token", 0.4
    m.mask_head_window, m.mask_head_window_stride = 64, 32
    m.mask_head = MaskEmbedHead(3 * 256, 8, 1, text_proj="talk2dino", image_proj="l2")
    sizes = []

    def backbone(x, seg, timestep=None, grad=False):
        sizes.append(tuple(x.shape[-2:]))
        seg["hw"] = (x.shape[-2] // 16, x.shape[-1] // 16)
        seg["features"] = {6: F.unfold(x, 16, stride=16).transpose(1, 2)}

    m._run_backbone = backbone
    for hw, n in (((64, 112), 3), ((80, 64), 2), ((48, 160), 4), ((128, 128), 9)):
        x = torch.randn(2, 3, *hw)
        assert m._use_windows(x, False) and not m._use_windows(x, True)
        sizes.clear()
        got = m._window_features(x)[6]
        whole = F.normalize(F.unfold(x, 16, stride=16).transpose(1, 2), dim=-1)
        assert len(sizes) == n and torch.allclose(got, whole, atol=1e-5), (hw, len(sizes))
    assert not m._use_windows(torch.zeros(1, 3, 64, 48), False)
    print("sliding windows: ok")


if __name__ == "__main__":
    test_owner_inference()
    test_first_synonym()
    test_windows()
    print("all aligned-classification checks passed")
