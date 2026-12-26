"""CPU checks of the two-stage Talk2DINO setup, without the PixelDiT checkpoint:

  1. MASK_HEAD.IMAGE_PROJ "norm" layer-normalises every patch *before* pooling,
     and the pooled path, the token path (prenormed) and dense_logits agree;
  2. caption_mil_scores (max / lse) and symmetric_infonce;
  3. the side adapter's decoder has no attention-bias output any more;
  4. SAN glue (a bare SAN without backbone): _head_logits, mask_head_tokens and
     the dense baseline use the mask head exactly as above;
  5. the mask cache (chunks, top_k) and the caption index;
  6. end to end: tools/train_talk2dino.py on a synthetic cache where every
     caption describes one mask of its image learns to retrieve the image, and
     writes a SAN checkpoint with the trained mask head.

    python tools/test_talk2dino_two_stage.py
"""
import os
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from san.model.concept_classifier import (  # noqa: E402
    MaskEmbedHead,
    caption_mil_scores,
    symmetric_infonce,
)
from san.model.mask_cache import CHUNK, load_cache, save_chunk, save_meta  # noqa: E402
from san.model.text_cache import caption_cache_settings, save_caption_cache  # noqa: E402

torch.manual_seed(0)


def head(C=48, D=32, L=1, proj="norm"):
    return MaskEmbedHead(C, D, num_layers=L, embed_dim=24, text_proj="talk2dino", image_proj=proj)


def test_norm_before_pooling():
    h = head()
    P, Q, C = 30, 5, 48
    # Un-normalised tokens with a few huge patches, as in the PixelDiT residual stream.
    feats = torch.randn(P, C) + 3.0
    feats[:3] *= 50.0
    w = torch.rand(Q, P)
    pooled = h.pooled_tokens({6: feats}, w)[6]
    ref = (w @ F.layer_norm(feats, (C,))) / w.sum(-1, keepdim=True)
    assert torch.allclose(pooled, ref, atol=1e-5)
    old = F.layer_norm((w @ feats) / w.sum(-1, keepdim=True), (C,))  # pool first, then norm
    assert not torch.allclose(F.normalize(pooled, dim=-1), F.normalize(old, dim=-1), atol=1e-2)
    emb = h.mask_embeddings({6: feats}, w)
    assert torch.allclose(emb, F.normalize(pooled, dim=-1), atol=1e-5)
    assert torch.allclose(emb, h.token_embeddings({6: pooled}, prenormed=True), atol=1e-6)
    # dense_logits = logits of one-patch masks
    concepts, vc = torch.randn(7, 32), torch.tensor([0, 1, 1, 2, 3, 4, 4])
    dense = h.dense_logits({6: feats}, concepts, vc, 5, chunk=8)
    onehot = h.logits({6: feats}, torch.eye(P), concepts, vc, 5)
    assert dense.shape == (P, 5) and torch.allclose(dense, onehot, atol=1e-4)
    # "mlp" keeps its learned per-layer LayerNorm after pooling (unchanged behaviour).
    hm = head(proj="mlp")
    assert torch.allclose(hm.pooled_tokens({6: feats}, w)[6], (w @ feats) / w.sum(-1, keepdim=True), atol=1e-4)
    print("norm before pooling / dense logits: ok")


def test_caption_loss():
    T, B, M, D = 4, 3, 5, 16
    txt = F.normalize(torch.randn(T, D), dim=-1)
    reg = F.normalize(torch.randn(B, M, D), dim=-1)
    valid = torch.rand(B, M) > 0.4
    valid[:, 0] = True
    s = torch.einsum("td,bmd->tbm", txt, reg).masked_fill(~valid[None], float("-inf"))
    assert torch.allclose(caption_mil_scores(txt, reg, valid, "max"), s.amax(-1))
    lse_small = caption_mil_scores(txt, reg, valid, "lse", tau=1e-4)
    assert torch.allclose(lse_small, s.amax(-1), atol=2e-3), "lse -> max as tau -> 0"
    lse_big = caption_mil_scores(txt, reg, valid, "lse", tau=1e4)
    mean = torch.where(valid[None], s, torch.zeros(())).sum(-1) / valid.sum(-1)[None]
    assert torch.allclose(lse_big, mean, atol=1e-3), "lse -> mean as tau -> inf"
    # An invalid candidate never wins, however similar.
    reg2 = reg.clone()
    reg2[1, 4] = txt[0]
    valid2 = valid.clone()
    valid2[1, 4] = False
    assert caption_mil_scores(txt, reg2, valid2)[0, 1] < 0.999
    try:
        caption_mil_scores(txt, reg, torch.zeros(B, M, dtype=torch.bool))
        raise AssertionError("an image without valid candidates must be refused")
    except ValueError:
        pass
    eye = torch.eye(6) * 50
    assert symmetric_infonce(eye) < 1e-6 and symmetric_infonce(torch.zeros(6, 6)) > 1.7
    print("caption MIL scores / symmetric InfoNCE: ok")


def test_decoder_without_bias():
    from san.model.side_adapter.pixeldit_side_adapter import MaskObjectnessDecoder

    dec = MaskObjectnessDecoder(in_channels=32, embed_channels=16, mlp_channels=24)
    out = dec(torch.randn(2, 7, 32), torch.randn(2, 32, 8, 6))
    assert len(out) == 2 and out[0].shape == (2, 7, 8, 6) and out[1].shape == (2, 7, 2)
    assert not hasattr(dec, "attn_mlp") and not hasattr(dec, "enable_attn_bias")
    print("side adapter decoder without attention bias: ok")


def bare_san(h, concepts, vc, names):
    from san.model.san import SAN

    m = SAN.__new__(SAN)
    torch.nn.Module.__init__(m)
    m.region_tokens = False
    m.mask_head_inference = "soft_vote"
    m.concept_classifier = None
    m.mask_head = h
    m.concept_embs = {"d": concepts}
    m.concept_variant_class = {"d": vc}
    m.class_labels = {"d": names}
    m.concept_synonym_reduce = "max"
    return m


def test_san_glue():
    h = head()
    concepts, vc = torch.randn(6, 32), torch.tensor([0, 0, 1, 2, 3, 3])
    m = bare_san(h, concepts, vc, ["a", "b", "c", "d"])
    B, hh, ww, C, Q = 2, 4, 5, 48, 3
    feats = torch.randn(B, hh * ww, C) * 5 + 1
    out = {"features": {6: feats}, "hw": (hh, ww), "keep": None}
    mask_preds = torch.randn(B, Q, 8, 10)
    weights = m.mask_head_weights(mask_preds, (hh, ww))
    ref_w = F.interpolate(mask_preds, size=(hh, ww), mode="bilinear", align_corners=False).sigmoid().flatten(2)
    assert torch.allclose(weights, ref_w)
    for i in range(B):
        got = m._head_logits(out, i, weights[i], "d")
        want = h.logits({6: feats[i]}, weights[i], concepts, vc, 4)
        assert torch.allclose(got, want, atol=1e-5)
        toks = m.mask_head_tokens(out, i, weights[i])
        assert torch.allclose(h.token_embeddings(toks, prenormed=True), h.mask_embeddings({6: feats[i]}, weights[i]))
    dense = m._dense_head_probs(out, "d")
    assert dense.shape == (B, 4, hh, ww)
    ref = h.dense_logits({6: feats[1]}, concepts, vc, 4).softmax(-1).t().reshape(4, hh, ww)
    assert torch.allclose(dense[1], ref, atol=1e-6)
    print("SAN mask-head glue (pooled tokens, dense baseline): ok")


def test_cache_and_index():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from train_talk2dino import CaptionIndex

    with tempfile.TemporaryDirectory() as d:
        save_meta(d, {"layers": [6], "image_proj": "norm", "prenormed": True})
        ids = [5, 9, 2, 7]
        rows = [
            {"image_id": i, "tokens": torch.full((4, 1, 3), float(i)), "objectness": torch.tensor([0.9, 0.8, 0.3, 0.1]),
             "area": torch.rand(4), "global": torch.zeros(1, 3)}
            for i in ids
        ]
        save_chunk(d, 1, rows[2:])
        save_chunk(d, 0, rows[:2])
        c = load_cache(d, top_k=2)
        assert c["image_ids"].tolist() == [2, 5, 7, 9]
        assert c["tokens"].shape == (4, 2, 1, 3) and c["tokens"][:, 0, 0, 0].tolist() == [2, 5, 7, 9]
        try:
            save_meta(d, {"layers": [4], "image_proj": "norm", "prenormed": True})
            raise AssertionError("other settings in the same cache directory must be refused")
        except ValueError:
            pass
    idx = CaptionIndex(torch.tensor([9, 2, 2, 11, 5, 2]), torch.tensor([2, 5, 7, 9]))
    assert idx.count.tolist() == [3, 1, 0, 1] and idx.dropped == 1
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        caps = idx.sample(torch.tensor([0, 1, 3]), g)
        assert caps[0].item() in (1, 2, 5) and caps[1].item() == 4 and caps[2].item() == 0
    caps, owner = idx.all_of(torch.tensor([3, 0]))
    assert caps.tolist() == [0, 1, 2, 5] and owner.tolist() == [0, 1, 1, 1]
    print("mask cache / caption index: ok")


def synthetic_caches(d, N=700, K=6, C=64, D=32, caps_per_image=3):
    """Every mask carries a random latent z; its token is f(z) for a fixed,
    unknown non-linear f, and a caption of the image is z of one of its masks
    (+ noise). A junk mask with low objectness is pure noise."""
    g = torch.Generator().manual_seed(1)
    W1, W2 = torch.randn(D, D, generator=g), torch.randn(C, D, generator=g)
    f = lambda z: torch.tanh(z @ W1.t()) @ W2.t()  # noqa: E731
    z = torch.randn(N, K, D, generator=g)
    tokens = f(z) + 0.3 * torch.randn(N, K, C, generator=g)
    tokens[:, -1] = 3 * torch.randn(N, C, generator=g)
    obj = torch.linspace(0.95, 0.6, K).repeat(N, 1)
    obj[:, -1] = 0.05
    tokens = F.layer_norm(tokens, (C,))  # the cache holds per-patch-normalised means
    meta = {"layers": [6], "image_proj": "norm", "prenormed": True, "top_k": K}
    mask_dir = os.path.join(d, "masks")
    save_meta(mask_dir, meta)
    for ci in range((N + CHUNK - 1) // CHUNK):
        save_chunk(mask_dir, ci, [
            {"image_id": 1000 + n, "tokens": tokens[n, :, None], "objectness": obj[n], "area": torch.rand(K),
             "global": tokens[n].mean(0, keepdim=True)}
            for n in range(ci * CHUNK, min(N, (ci + 1) * CHUNK))
        ])
    img_ids, cap_ids, embs = [], [], []
    for n in range(N):
        for j in range(caps_per_image):
            k = int(torch.randint(K - 1, (1,), generator=g))
            img_ids.append(1000 + n)
            cap_ids.append(len(cap_ids))
            embs.append(4 * z[n, k] + 0.2 * torch.randn(D, generator=g))
    cap_path = os.path.join(d, "captions.pt")
    save_caption_cache(cap_path, caption_cache_settings("ViT-B-16", "openai"),
                       torch.tensor(img_ids), torch.tensor(cap_ids), torch.stack(embs))
    stage1 = os.path.join(d, "stage1.pth")
    torch.save({"model": {"side_adapter_network.w": torch.ones(2), "mask_head.old": torch.zeros(1)},
                "iteration": 3000}, stage1)
    return mask_dir, cap_path, stage1


def test_train_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        mask_dir, cap_path, stage1 = synthetic_caches(d)
        out = os.path.join(d, "out")
        cmd = [
            sys.executable, os.path.join(ROOT, "tools", "train_talk2dino.py"),
            "--config-file", os.path.join(ROOT, "configs", "talk2dino_stage2_captions.yaml"),
            "--mask-cache", mask_dir, "--caption-cache", cap_path, "--stage1-weights", stage1,
            "--output", out, "--epochs", "25", "--batch-size", "50", "--lr", "2e-3",
            "--warmup-steps", "20", "--val-images", "100", "--use-global", "--device", "cpu",
        ]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-3000:], r.stderr[-3000:])
            raise AssertionError("train_talk2dino.py failed")
        import json

        hist = json.load(open(os.path.join(out, "retrieval.json")))
        first, last = hist[0]["t2i_R@1"], hist[-1]["t2i_R@1"]
        print(f"  held-out caption->image R@1 (100 images, chance 1%): epoch 0 {first:.1f}% -> last {last:.1f}%,"
              f" whole image wins the max {hist[-1]['global_wins_%']:.1f}% of the time")
        assert last > 60.0 and last > first, hist[-1]
        ck = torch.load(os.path.join(out, "model_final.pth"), map_location="cpu", weights_only=False)
        keys = set(ck["model"])
        assert "side_adapter_network.w" in keys and "mask_head.old" not in keys
        want = {"mask_head." + k for k in MaskEmbedHead(64, 32, num_layers=1, embed_dim=768, text_proj="talk2dino",
                                                        image_proj="norm").state_dict()}
        assert want <= keys, want - keys
        assert ck["model"]["mask_head.text_proj.0.weight"].shape == (64, 32)
        assert "iteration" not in ck
    print("end-to-end caption training on synthetic caches: ok")


if __name__ == "__main__":
    test_norm_before_pooling()
    test_caption_loss()
    test_decoder_without_bias()
    test_san_glue()
    test_cache_and_index()
    test_train_end_to_end()
    print("all two-stage Talk2DINO checks passed")
