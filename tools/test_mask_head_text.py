"""CPU checks of the mask head's text side: TEXT_PROJ "frozen" and the text
anchor loss (MODEL.CONCEPT.MASK_HEAD.TEXT_ANCHOR_WEIGHT / TEXT_ANCHOR_VOCAB).

    python tools/test_mask_head_text.py
"""
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from san.model.concept_classifier import (  # noqa: E402
    MaskEmbedHead,
    load_vocabulary,
    text_standardization,
)

FEAT, TEXT, LAYERS, K, Q, P = 48, 40, 2, 7, 5, 16


def anisotropic_text(n, seed=0):
    """Text vectors like LLM hidden states: a large shared offset, uneven scales."""
    g = torch.Generator().manual_seed(seed)
    scale = torch.ones(TEXT)
    scale[:3] = 50.0  # outlier dimensions
    return 30.0 + torch.randn(n, TEXT, generator=g) * scale


def features():
    g = torch.Generator().manual_seed(1)
    return {k: torch.randn(P, FEAT, generator=g) for k in range(1, LAYERS + 1)}, torch.rand(Q, P, generator=g)


def test_standardization():
    c = anisotropic_text(64)
    mean, std = text_standardization(c)
    assert mean.shape == std.shape == (TEXT,)
    z = (c - mean) / std
    assert z.mean(0).abs().max() < 1e-4
    # Raw vectors are nearly parallel (shared offset); standardised ones are not.
    raw = torch.nn.functional.normalize(c, dim=-1)
    std_n = torch.nn.functional.normalize(z, dim=-1)
    off = ~torch.eye(64, dtype=torch.bool)
    assert (raw @ raw.t())[off].mean() > 0.5
    assert (std_n @ std_n.t())[off].abs().mean() < 0.3
    # Floor: a constant dimension is not divided by ~0.
    c2 = c.clone()
    c2[:, 5] = 1.0
    _, std2 = text_standardization(c2)
    assert std2[5] > 0


def test_frozen():
    anchor = anisotropic_text(64)
    mean, std = text_standardization(anchor)
    head = MaskEmbedHead(FEAT, TEXT, LAYERS, embed_dim=16, hidden_dim=24, text_proj="frozen",
                         text_mean=mean, text_std=std)
    assert head.text_proj is None
    assert head.img_mlp[-1].out_features == TEXT  # embed_dim ignored
    assert not any(n.startswith("text_proj") for n, _ in head.named_parameters())
    # Buffers are not saved: checkpoints only hold parameters.
    assert not any(k in head.state_dict() for k in ("text_mean", "text_std", "anchor_concepts"))
    assert head.text_anchor_loss() is None

    concepts = anisotropic_text(K, seed=3)
    before = head.text_embeddings(concepts).clone()
    assert torch.allclose(before, head.reference_text(concepts))
    feats, weights = features()
    logits = head.logits(feats, weights, concepts, torch.arange(K), K)
    assert logits.shape == (Q, K)
    opt = torch.optim.SGD(head.parameters(), lr=0.1)
    torch.nn.functional.cross_entropy(logits, torch.randint(0, K, (Q,))).backward()
    assert all(p.grad is not None for p in head.parameters())
    opt.step()
    # Training cannot move the class names: the text side has no parameters.
    assert torch.equal(head.text_embeddings(concepts), before)

    try:
        MaskEmbedHead(FEAT, TEXT, LAYERS, text_proj="frozen")
    except ValueError:
        pass
    else:
        raise AssertionError("frozen without statistics should raise")


def test_linear_unchanged_state_dict():
    """Without the new options the parameters are exactly the old ones, so
    checkpoints from before this change load strictly."""
    head = MaskEmbedHead(FEAT, TEXT, LAYERS, embed_dim=16, hidden_dim=24, text_proj="linear")
    keys = set(head.state_dict())
    assert keys == {
        "layer_norms.0.weight", "layer_norms.0.bias", "layer_norms.1.weight", "layer_norms.1.bias",
        "layer_logits", "img_mlp.0.weight", "img_mlp.0.bias", "img_mlp.3.weight", "img_mlp.3.bias",
        "text_proj.0.weight", "text_proj.0.bias", "text_proj.1.weight", "text_proj.1.bias", "logit_scale",
    }, keys
    head2 = MaskEmbedHead(FEAT, TEXT, LAYERS, embed_dim=16, hidden_dim=24, text_proj="linear",
                          text_mean=torch.zeros(TEXT), text_std=torch.ones(TEXT),
                          anchor_concepts=anisotropic_text(8))
    head2.load_state_dict(head.state_dict(), strict=True)
    assert head.text_anchor_loss() is None  # no anchors given


def test_anchor_loss():
    torch.manual_seed(0)
    anchor = anisotropic_text(200)
    mean, std = text_standardization(anchor)
    for proj in ("linear", "mlp"):
        head = MaskEmbedHead(FEAT, TEXT, LAYERS, embed_dim=16, hidden_dim=24, text_proj=proj,
                             text_mean=mean, text_std=std, anchor_concepts=anchor)
        l0 = head.text_anchor_loss()
        assert l0 is not None and l0.item() > 0 and l0.requires_grad
        l0.backward()
        assert all(p.grad is not None for p in head.text_proj.parameters())
        assert head.img_mlp[0].weight.grad is None  # the anchor touches the text side only
        opt = torch.optim.Adam(head.text_proj.parameters(), lr=1e-2)
        for _ in range(200):
            opt.zero_grad()
            head.text_anchor_loss().backward()
            opt.step()
        l1 = head.text_anchor_loss().item()
        assert l1 < l0.item(), (proj, l0.item(), l1)
    # Subsampling above max_concepts.
    assert head.text_anchor_loss(max_concepts=32).ndim == 0


def test_vocabulary_file():
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("# generic nouns\nlamp\n\nchandelier\nlamp\nsofa, couch\n")
    try:
        assert load_vocabulary(f.name) == ["lamp", "chandelier", "sofa, couch"]
    finally:
        os.unlink(f.name)


if __name__ == "__main__":
    test_standardization()
    test_frozen()
    test_linear_unchanged_state_dict()
    test_anchor_loss()
    test_vocabulary_file()
    print("mask head text side: all checks passed")
