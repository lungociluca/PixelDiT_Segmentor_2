"""CPU checks of the CLIP / Talk2DINO text side of the mask head
(MODEL.CONCEPT.MASK_HEAD.TEXT_ENCODER "clip", TEXT_PROJ "talk2dino") and of the
text-embedding caches (san/model/text_cache.py).

    python tools/test_talk2dino_text.py
"""
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from san.model.concept_classifier import (  # noqa: E402
    MaskEmbedHead,
    class_name_variants,
    encode_concepts_sentence,
    text_standardization,
)
from san.model.text_cache import (  # noqa: E402
    anchor_vocab_key,
    class_cache_settings,
    load_class_cache,
    load_prompt_cache,
    save_class_cache,
    save_prompt_cache,
)

FEAT, TEXT, EMBED, LAYERS, Q, P = 48, 32, 24, 1, 5, 16
NAMES = ["cat", "diningtable", "chest of drawers, chest, bureau, dresser", "sky-other-merged"]


def fake_encoder(dim=TEXT):
    """Deterministic stand-in for CLIP encode_text: one vector per prompt string."""
    seen = []

    def encode(prompts):
        seen.extend(prompts)
        out = []
        for p in prompts:
            g = torch.Generator().manual_seed(abs(hash(p)) % (2 ** 31))
            out.append(torch.randn(dim, generator=g))
        return torch.stack(out)

    return encode, seen


def test_sentence_encoding():
    encode, seen = fake_encoder()
    embs, vc = encode_concepts_sentence(encode, NAMES, template="A picture of a {target}",
                                        clean_names=True, split_synonyms=True)
    variants = [v for n in NAMES for v in class_name_variants(n, True, True)]
    assert embs.shape == (len(variants), TEXT)
    assert vc.tolist() == [k for k, n in enumerate(NAMES) for _ in class_name_variants(n, True, True)]
    assert "A picture of a dining table" in seen and "A picture of a sky" in seen
    assert "A picture of a bureau" in seen
    # Template ensemble = mean over the templates of each variant.
    encode2, _ = fake_encoder()
    t = ["A picture of a {target}", "A photo of a {target}."]
    e2, _ = encode_concepts_sentence(encode2, ["cat"], template=t, batch_size=1)
    ref = torch.stack([encode2(["A picture of a cat"])[0], encode2(["A photo of a cat."])[0]]).mean(0)
    assert torch.allclose(e2[0], ref)
    try:
        encode_concepts_sentence(encode, ["cat"], template="no target here")
        raise AssertionError("bad template accepted")
    except ValueError:
        pass


def test_talk2dino_head():
    torch.manual_seed(0)
    head = MaskEmbedHead(FEAT, TEXT, LAYERS, embed_dim=EMBED, hidden_dim=40, text_proj="talk2dino")
    lin_a, act, lin_b = head.text_proj
    assert isinstance(act, torch.nn.Tanh)
    assert (lin_a.in_features, lin_a.out_features, lin_b.out_features) == (TEXT, EMBED, EMBED)
    t = torch.randn(6, TEXT) * 5
    ref = torch.nn.functional.normalize(lin_b(torch.tanh(lin_a(t))), dim=-1)
    assert torch.allclose(head.text_embeddings(t), ref, atol=1e-6)
    # End to end: logits and gradients reach psi, the image MLP and the scale.
    feats = {6: torch.randn(P, FEAT)}
    w = torch.rand(Q, P)
    vc = torch.tensor([0, 1, 1, 2, 3, 3])
    logits = head.logits(feats, w, t, vc, num_classes=4, reduce="max")
    assert logits.shape == (Q, 4)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 3, 0])).backward()
    for name, p in head.named_parameters():
        if name == "layer_logits":  # softmax over a single layer: constant
            continue
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    # Region-token path (tokens instead of pooled features).
    out = head.logits(None, None, t, vc, 4, tokens={6: torch.randn(Q, FEAT)})
    assert out.shape == (Q, 4)
    # Anchor loss runs on psi too.
    mean, std = text_standardization(t)
    head2 = MaskEmbedHead(FEAT, TEXT, LAYERS, embed_dim=EMBED, text_proj="talk2dino",
                          text_mean=mean, text_std=std, anchor_concepts=t)
    assert head2.text_anchor_loss() is not None


def test_image_proj_none():
    torch.manual_seed(0)
    t = torch.randn(6, TEXT) * 5
    vc = torch.tensor([0, 1, 1, 2, 3, 3])
    tok = torch.randn(Q, FEAT) * 3 + 1
    for mode in ("none", "norm"):
        head = MaskEmbedHead(FEAT, TEXT, 1, embed_dim=EMBED, text_proj="talk2dino", image_proj=mode)
        # Nothing trainable on the vision side; psi maps straight into the token space.
        assert head.img_mlp is None and head.layer_norms is None
        assert head.embed_dim == FEAT and head.text_proj[-1].out_features == FEAT
        names = {n for n, _ in head.named_parameters()}
        assert names == {"layer_logits", "logit_scale", "text_proj.0.weight", "text_proj.0.bias",
                         "text_proj.2.weight", "text_proj.2.bias"}, names
        img = head.token_embeddings({6: tok})
        ref = tok if mode == "none" else torch.nn.functional.layer_norm(tok, (FEAT,))
        assert torch.allclose(img, torch.nn.functional.normalize(ref, dim=-1), atol=1e-6), mode
        logits = head.logits(None, None, t, vc, 4, tokens={6: tok})
        exp = (img @ head.text_embeddings(t).T) * head.logit_scale.exp()
        exp = torch.stack([exp[:, vc == k].max(-1).values for k in range(4)], -1)
        assert torch.allclose(logits, exp, atol=1e-5), mode
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 3, 0])).backward()
        assert head.text_proj[0].weight.grad.abs().sum() > 0 and head.logit_scale.grad is not None
        # Pooled-feature path: "norm" layer-normalises every patch before pooling
        # (Talk2DINO), then the pooled tokens are embedded without a second norm.
        feats, w = {6: torch.randn(P, FEAT) * 3 + 1}, torch.rand(Q, P)
        per_patch = feats[6] if mode == "none" else torch.nn.functional.layer_norm(feats[6], (FEAT,))
        pooled = {6: (w @ per_patch) / w.sum(-1, keepdim=True)}
        assert torch.allclose(head.pooled_tokens(feats, w)[6], pooled[6], atol=1e-5), mode
        assert torch.allclose(
            head.mask_embeddings(feats, w), head.token_embeddings(pooled, prenormed=True), atol=1e-5
        ), mode
    # Default unchanged ("mlp"): same modules as before, so old checkpoints load.
    old = MaskEmbedHead(FEAT, TEXT, 1, embed_dim=EMBED, text_proj="talk2dino")
    assert old.img_mlp is not None and len(old.layer_norms) == 1 and old.embed_dim == EMBED
    for bad in (dict(image_proj="linear"), dict(text_proj="frozen", image_proj="none")):
        try:
            MaskEmbedHead(FEAT, TEXT, 1, text_mean=torch.zeros(TEXT), text_std=torch.ones(TEXT), **bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass


def test_in_batch_infonce():
    from san.model.concept_classifier import in_batch_infonce

    F = torch.nn.functional
    torch.manual_seed(0)
    K = 10
    logits = torch.randn(7, K) * 3
    targets = torch.tensor([4, 1, 4, 7, 1, 1, 9])
    # Reference with explicit loops: present classes 1, 4, 7, 9.
    present = [1, 4, 7, 9]
    sim = logits[:, present]
    t = torch.tensor([present.index(int(c)) for c in targets])
    m2t = torch.stack([-sim[i].log_softmax(0)[t[i]] for i in range(7)]).mean()
    t2m = []
    for p in range(4):
        lp = sim[:, p].log_softmax(0)
        t2m.append(-lp[t == p].mean())
    ref = 0.5 * (m2t + torch.stack(t2m).mean())
    got = in_batch_infonce(logits, targets)
    assert torch.allclose(got, ref, atol=1e-6), (got, ref)
    # Absent classes do not matter; only the in-batch prompts are negatives.
    l2 = logits.clone()
    l2[:, [0, 2, 3, 5, 6, 8]] += 100.0
    assert torch.allclose(in_batch_infonce(l2, targets), got, atol=1e-6)
    # One mask per class, CLIP's square case: matches the textbook symmetric loss.
    sq = torch.randn(5, 5)
    clip = 0.5 * (F.cross_entropy(sq, torch.arange(5)) + F.cross_entropy(sq.T, torch.arange(5)))
    assert torch.allclose(in_batch_infonce(sq, torch.arange(5)), clip, atol=1e-6)
    # Gradients flow; a single mask of a single class gives no signal.
    x = logits.clone().requires_grad_()
    in_batch_infonce(x, targets).backward()
    assert x.grad[:, [1, 4, 7, 9]].abs().sum() > 0 and x.grad[:, [0, 2]].abs().sum() == 0
    assert in_batch_infonce(torch.randn(1, K), torch.tensor([3])).item() == 0.0


def test_class_cache():
    encode, _ = fake_encoder()
    settings = class_cache_settings("ViT-B-16", "openai", ["A picture of a {target}"], True, True)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "sub", "classes.pt")
        e1, v1 = encode_concepts_sentence(encode, NAMES, clean_names=True, split_synonyms=True)
        save_class_cache(path, settings, {"coco": (NAMES, e1, v1)})
        e2, v2 = encode_concepts_sentence(encode, ["dog", "tree"], clean_names=True, split_synonyms=True)
        # Merge: a second run adds a vocabulary and keeps the first.
        save_class_cache(path, settings, {"ade": (["dog", "tree"], e2, v2)})
        vocab = os.path.join(d, "anchor.txt")
        ak = anchor_vocab_key(vocab)
        save_class_cache(path, settings, {ak: (["lamp"], e2[:1], torch.tensor([0]))})
        got = load_class_cache(path, settings, {"coco": NAMES, "ade": ["dog", "tree"], ak: ["lamp"]})
        assert torch.equal(got["coco"][0], e1) and torch.equal(got["coco"][1], v1)
        assert torch.equal(got["ade"][0], e2)
        # Every mismatch is refused.
        for bad in (
            lambda: load_class_cache(path, settings, {"voc": ["x"]}),                      # missing dataset
            lambda: load_class_cache(path, settings, {"coco": NAMES[::-1]}),               # names changed
            lambda: load_class_cache(path, dict(settings, templates=["A photo of {target}"]), {"coco": NAMES}),
            lambda: load_class_cache(path, dict(settings, clip_model="ViT-L-14"), {"coco": NAMES}),
            lambda: load_class_cache(os.path.join(d, "none.pt"), settings, {"coco": NAMES}),
            lambda: load_class_cache("", settings, {"coco": NAMES}),
        ):
            try:
                bad()
                raise AssertionError("mismatched cache accepted")
            except (KeyError, ValueError, FileNotFoundError):
                pass
        # Other settings: no merge, the old vocabularies are dropped.
        other = dict(settings, split_synonyms=False)
        save_class_cache(path, other, {"ade": (["dog", "tree"], e2, v2)})
        try:
            load_class_cache(path, other, {"coco": NAMES})
            raise AssertionError("stale vocabulary kept across settings")
        except KeyError:
            pass


def test_prompt_cache():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prompt.pt")
        emb, mask = torch.randn(1, 1, 300, 8, dtype=torch.bfloat16), torch.ones(1, 300, dtype=torch.long)
        save_prompt_cache(path, "gemma-2-2b-it", "hello", emb, mask, 7)
        e, m, n = load_prompt_cache(path, "gemma-2-2b-it", "hello")
        assert e.dtype == torch.float32 and torch.equal(e, emb.float()) and torch.equal(m, mask) and n == 7
        # The empty prompt (MODEL.PIXELDIT.CONDITION "empty") is a prompt like any other.
        empty = os.path.join(d, "empty.pt")
        save_prompt_cache(empty, "gemma-2-2b-it", "", emb, mask, 1)
        assert load_prompt_cache(empty, "gemma-2-2b-it", "")[2] == 1
        for p, args in ((path, ("gemma-2-9b", "hello")), (path, ("gemma-2-2b-it", "other prompt")),
                        (path, ("gemma-2-2b-it", "")), (empty, ("gemma-2-2b-it", "hello"))):
            try:
                load_prompt_cache(p, *args)
                raise AssertionError("mismatched prompt cache accepted")
            except ValueError:
                pass


if __name__ == "__main__":
    for fn in (test_sentence_encoding, test_talk2dino_head, test_image_proj_none, test_in_batch_infonce, test_class_cache, test_prompt_cache):
        fn()
        print(f"ok  {fn.__name__}")
