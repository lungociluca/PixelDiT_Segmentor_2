"""Checks for MODEL.CONCEPT.MASK_HEAD.SPACE "attention": the mask head compares the
masks with the class names in the attention output space of MASK_HEAD.LAYERS
(concept tokens vs region tokens / pooled image tokens), without the PixelDiT
checkpoint, the text encoder or detectron2 (tiny random PixelDiT, stubs from
tools/test_class_prompt.py). CPU or GPU.

Run from the repo root:  python tools/test_attention_space.py
It checks:
  1. PixDiT_T2I returns the concepts' and image tokens' attention outputs of the
     requested blocks, before ("pre_proj") or after ("post_proj") the output
     projections (post = proj(pre)); concept tokens leave the image stream
     unchanged; each image's concept features are those of the image alone;
     concept tokens may run for features only (no concept scores);
  2. region_forward(return_attn) returns the same region tokens plus their
     attention output (post = proj_x(pre));
  3. MaskEmbedHead with per-call text statistics = standardisation over the given
     vocabulary, then cosine;
  4. SAN end to end (shared pass and separate concept pass, region tokens and
     pooled image tokens): the head logits equal the cosine of the mapped region /
     pooled attention outputs with the standardised concept attention outputs of
     the same pass; the training vocabulary (held-out classes) selects the
     concepts; the loss reaches the head's image side and the mask weights.
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("test_class_prompt", os.path.join(ROOT, "tools", "test_class_prompt.py"))
tcp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tcp)  # stubs + tiny model helpers (its checks only run as __main__)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from san.model.concept_classifier import MaskEmbedHead, text_standardization  # noqa: E402

device = tcp.device
D_TXT = tcp.D_TXT
HIDDEN = 96


def close(a, b, tol=1e-4):
    return (a.float() - b.float()).abs().max().item() < tol


def check_core_attention_outputs():
    san = tcp.tiny_san(layer_count=4)
    core = san.model.core
    torch.manual_seed(1)
    x = torch.randn(2, 3, 64, 64, device=device)
    t = torch.full((2,), 0.4, device=device)
    y = torch.randn(1, 300, D_TXT, device=device) * 20
    concepts = torch.randn(5, D_TXT, device=device) * 20
    out = {}
    with torch.no_grad():
        for space in ("pre_proj", "post_proj"):
            seg = {"feature_layers": [3], "concepts": concepts, "concept_layers": [],
                   "concept_feature_layers": [3], "image_attn_layers": [3], "attn_space": space}
            core(x, t, y, segment_data=seg)
            assert seg["concept_scores"] == {}
            assert seg["concept_features"][3].shape == (2, 5, HIDDEN)
            assert seg["image_attn_features"][3].shape == (2, 256 // 16, HIDDEN)
            out[space] = seg
        attn = core.patch_blocks[2].attn
        assert close(out["post_proj"]["concept_features"][3], attn.proj_y(out["pre_proj"]["concept_features"][3]))
        assert close(out["post_proj"]["image_attn_features"][3], attn.proj_x(out["pre_proj"]["image_attn_features"][3]))
        # The image stream does not see the concepts.
        plain = {"feature_layers": [3]}
        core(x, t, y, segment_data=plain)
        assert close(plain["features"][3], out["pre_proj"]["features"][3], 1e-5)
        # Per image = the image alone (concepts attend to their own image only).
        one = {"feature_layers": [], "concepts": concepts, "concept_feature_layers": [3]}
        core(x[1:], t[1:], y, segment_data=one)
        assert close(one["concept_features"][3][0], out["pre_proj"]["concept_features"][3][1])
        assert not close(out["pre_proj"]["concept_features"][3][0], out["pre_proj"]["concept_features"][3][1])
        # Concept-score path unchanged by the extra outputs.
        a, b = {"feature_layers": [], "concepts": concepts, "concept_layers": [2]}, \
               {"feature_layers": [], "concepts": concepts, "concept_layers": [2], "concept_feature_layers": [3]}
        core(x, t, y, segment_data=a)
        core(x, t, y, segment_data=b)
        assert close(a["concept_scores"][2], b["concept_scores"][2], 1e-5)
    print("core attention outputs (pre / post proj, image stream untouched, per image): ok")


def check_region_return_attn():
    san = tcp.tiny_san(layer_count=4)
    core = san.model.core
    x = torch.randn(1, 3, 64, 64, device=device)
    seg = {"feature_layers": [], "block_input_layers": [3]}
    with torch.no_grad():
        core(x, torch.full((1,), 0.4, device=device), torch.randn(1, 300, D_TXT, device=device), segment_data=seg)
        r0 = torch.randn(1, 3, HIDDEN, device=device)
        ctx = seg["block_ctx"]
        r_plain = core.region_forward(3, r0, seg["block_inputs"][3], ctx)
        r_pre, a_pre = core.region_forward(3, r0, seg["block_inputs"][3], ctx, return_attn="pre_proj")
        r_post, a_post = core.region_forward(3, r0, seg["block_inputs"][3], ctx, return_attn="post_proj")
    assert close(r_plain, r_pre, 1e-6) and close(r_plain, r_post, 1e-6)
    assert close(a_post, core.patch_blocks[2].attn.proj_x(a_pre))
    print("region_forward attention output: ok")


def check_head_per_call_stats():
    head = MaskEmbedHead(HIDDEN, HIDDEN, num_layers=1, text_proj="frozen", text_stats="per_call").to(device)
    c = torch.randn(7, HIDDEN, device=device) * 5 + 3
    m, s = text_standardization(c)
    assert close(head.text_embeddings(c), F.normalize((c - m) / s, dim=-1), 1e-5)
    tok = {3: torch.randn(4, HIDDEN, device=device)}
    img = head.token_embeddings(tok)
    var = torch.arange(7, device=device)
    assert close(head.logits(None, None, c, var, 7, tokens=tok),
                 img @ head.text_embeddings(c).t() * head.logit_scale.exp(), 1e-4)
    print("mask head with per-call text statistics: ok")


def attention_san(region):
    san = tcp.tiny_san(layer_count=4)
    K = 5
    san.concept_embs = {"ds": torch.randn(K + 1, D_TXT, device=device) * 20}     # 6 variants
    san.concept_variant_class = {"ds": torch.tensor([0, 1, 2, 2, 3, 4], device=device)}  # class 2: 2 synonyms
    san.concept_position = 3
    san.concept_layers = []
    san.concept_adapter = None
    san.concept_cosine = False
    san.concept_synonym_reduce = "max"
    san.mask_head_only = True
    san.mask_head_space = "attention"
    san.mask_head_attn_output = "pre_proj"
    san.mask_head_layers = [3]
    san.region_tokens = region
    san.region_blocks = [2, 3] if region else []
    san.region_bias = "mask"
    san.region_bias_clamp = 20.0
    san.region_rope = "centroid"
    san.feature_layers = [1, 3]
    san.concept_timestep = 0.4
    san.concept_noise_seed = 0
    san.image_adapter = None
    san.shared_pass = True
    san.mask_head = MaskEmbedHead(HIDDEN, HIDDEN, num_layers=1, text_proj="frozen", text_stats="per_call").to(device)
    san.side_adapter_network = tcp._FakeSideAdapter()
    return san


def check_san(region):
    san = attention_san(region)
    x = torch.randn(2, 3, 64, 64, device=device)
    # Training vocabulary without class 1 (held out): variants 0, 2, 3, 4, 5.
    keep = torch.tensor([0, 2, 3, 4], device=device)
    remap = torch.full((5,), -1, dtype=torch.long, device=device)
    remap[keep] = torch.arange(4, device=device)
    san.concept_train_vocab = {"ds": (keep, remap)}
    weights = torch.rand(3, 16, device=device, requires_grad=True)
    for mode in ("shared", "separate"):
        san.training = True
        if mode == "shared":
            san.shared_pass = True
            with torch.no_grad():
                _, _, out = san._call_model_shared(x, "ds")
        else:
            san.shared_pass = False
            with torch.no_grad():
                out = san.concept_pass(x, "ds", train=True, keep=keep)
        cf = out["concept_features"][3]
        assert cf.shape == (2, 5, HIDDEN), cf.shape   # the 5 kept variants
        logits = san._head_logits(out, 1, weights, "ds")
        assert logits.shape == (3, 4)                 # 4 kept classes
        # Reference: same pass, by hand.
        if region:
            img_in = san._region_token_states(out, 1, weights)[3]
        else:
            w = weights.float()
            img_in = (w @ out["image_attn_features"][3][1].float()) / w.sum(-1, keepdim=True)
        img = san.mask_head.token_embeddings({3: img_in})
        txt = san.mask_head.text_embeddings(cf[1].float())
        s = img @ txt.t()                                         # (3, 5 variants)
        ref = torch.stack([s[:, 0], s[:, 1:3].max(-1).values, s[:, 3], s[:, 4]], dim=1)
        ref = ref * san.mask_head.logit_scale.exp()
        assert close(logits, ref, 1e-4), (mode, region)
        # Region tokens: their attention output, not their state after the block.
        if region:
            san.mask_head_space = "text"
            state = san._region_token_states(out, 1, weights)[3]
            san.mask_head_space = "attention"
            assert not close(img_in, state, 1e-2)
        loss = F.cross_entropy(logits, torch.tensor([0, 1, 3], device=device))
        san.mask_head.zero_grad()
        weights.grad = None
        loss.backward()
        assert san.mask_head.img_mlp[0].weight.grad.abs().sum() > 0
        assert weights.grad is not None and weights.grad.abs().sum() > 0
    print(f"SAN attention-space mask head ({'region tokens' if region else 'pooled image tokens'}, "
          f"shared and separate pass, training vocabulary): ok")


if __name__ == "__main__":
    check_core_attention_outputs()
    check_region_return_attn()
    check_head_per_call_stats()
    check_san(region=True)
    check_san(region=False)
    print("all attention-space checks passed")
