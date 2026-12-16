"""Checks for the SAN-style region tokens (MODEL.CONCEPT.REGION_TOKENS), without
the PixelDiT checkpoint (tiny randomly initialised model, CPU or GPU).

Run from the repo root:  python tools/smoke_test_region_tokens.py
It checks:
  1. block_input_layers caches the input of each requested block (= the output
     of the previous one) and leaves the image features unchanged;
  2. MMDiTBlockT2I.region_forward computes exactly the image-stream update: a
     region token initialised as image token j, with identity RoPE and image key
     j masked out (its own key stands in for it), reproduces the block's output
     for token j;
  3. the attention bias restricts what a region token reads: image tokens under
     a -inf bias can change without changing the output;
  4. gradients reach the region tokens and the bias, not the frozen weights;
  5. MaskEmbedHead.logits(tokens=...) matches the pooling path when the tokens
     are the pooled features;
  6. region RoPE: a one-hot mask on patch j gives exactly patch j's RoPE, and a
     region token rotated to patch j reproduces the block's output for token j
     with the real 2D RoPE (not only with identity RoPE as in 2);
  7. the side adapter's learned attention bias (REGION_TOKENS.BIAS learned):
     shape [B, layers, heads, Q, h, w], zero at init, computed for the final
     output only, gradients into its branch (and, unless detached, the queries).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

import t2i.config as local_config
from san.model.concept_classifier import MaskEmbedHead
from san.model.side_adapter.pixeldit_side_adapter import MaskObjectnessDecoder
from t2i.pixdit_core.pixeldit_t2i import PixDiT_T2I

device = "cuda" if torch.cuda.is_available() else "cpu"
local_config.device = device
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def tiny_core(blocks=4):
    local_config.layer_count = blocks
    core = PixDiT_T2I(
        hidden_size=96, num_groups=4, patch_depth=14, txt_embed_dim=32, txt_max_length=8
    ).to(device).eval()
    # Random (non-zero) adaLN / projections, so the residual branches matter.
    with torch.no_grad():
        for p in core.parameters():
            if p.dim() > 1:
                p.normal_(0, 0.05)
    core.requires_grad_(False)
    return core


def check_block_input_cache():
    core = tiny_core(4)
    x = torch.randn(2, 3, 128, 96, device=device)
    t = torch.full((2,), 0.4, device=device)
    y = torch.randn(1, 8, 32, device=device)
    seg = {"feature_layers": [2, 4], "block_input_layers": [3, 4]}
    ref = {"feature_layers": [2, 4]}
    with torch.no_grad():
        core(x, t, y, segment_data=seg)
        core(x, t, y, segment_data=ref)
    assert sorted(seg["block_inputs"]) == [3, 4], seg["block_inputs"].keys()
    assert torch.equal(seg["block_inputs"][3][0], seg["features"][2])
    for k in (2, 4):
        assert torch.equal(seg["features"][k], ref["features"][k]), k
    ctx = seg["block_ctx"]
    assert set(ctx) == {"c", "pos", "pos_txt", "attn_mask"}, ctx.keys()

    # Only the inputs requested: blocks 1..3 run for block_input_layers [4].
    calls = []
    hooks = [b.register_forward_hook(lambda m, i, o, k=k: calls.append(k)) for k, b in enumerate(core.patch_blocks)]
    seg = {"feature_layers": [], "block_input_layers": [4]}
    with torch.no_grad():
        core(x, t, y, segment_data=seg)
    for h in hooks:
        h.remove()
    assert calls == [0, 1, 2], calls
    assert seg["block_inputs"][4][0].shape == (2, 48, 96)
    print("block input cache: ok")


def _block_inputs(L=48, Ny=8, C=96, B=1):
    x = torch.randn(B, L, C, device=device)
    y = torch.randn(B, Ny, C, device=device)
    c = torch.randn(B, 1, C, device=device)
    hd = C // 4
    pos = torch.polar(torch.ones(L, hd // 2, device=device), torch.zeros(L, hd // 2, device=device))
    return x, y, c, pos


def check_region_equals_image_stream():
    core = tiny_core(1)
    block = core.patch_blocks[0]
    x, y, c, pos = _block_inputs()
    L = x.shape[1]
    with torch.no_grad():
        x_out, _ = block(x, y, c, pos, None, None)
        for j in (0, 17, L - 1):
            bias = torch.zeros(1, 1, 1, L, device=device)
            bias[..., j] = float("-inf")  # its own key replaces image key j
            r = block.region_forward(x[:, j:j + 1], x, y, c, pos, None, None, bias)
            err = (r[0, 0] - x_out[0, j]).abs().max().item()
            assert err < 1e-4, (j, err)
    print("region token == image-stream update: ok")


def check_bias_restricts():
    core = tiny_core(1)
    block = core.patch_blocks[0]
    x, y, c, pos = _block_inputs()
    L = x.shape[1]
    inside = torch.zeros(L, dtype=torch.bool, device=device)
    inside[10:20] = True
    bias = torch.zeros(1, 1, 1, L, device=device).masked_fill(~inside, float("-inf"))
    x2 = x.clone()
    x2[:, ~inside] = torch.randn_like(x2[:, ~inside])
    r0 = torch.randn(1, 1, 96, device=device)
    with torch.no_grad():
        a = block.region_forward(r0, x, y, c, pos, None, None, bias)
        b = block.region_forward(r0, x2, y, c, pos, None, None, bias)
        d = block.region_forward(r0, x2, y, c, pos, None, None, None)
    assert (a - b).abs().max().item() < 1e-5, "masked-out image tokens leaked into the region token"
    assert (a - d).abs().max().item() > 1e-4, "the bias has no effect"
    print("attention bias restricts the region tokens: ok")


def check_gradients():
    core = tiny_core(2)
    x, y, c, pos = _block_inputs()
    L = x.shape[1]
    ctx = {"c": c, "pos": pos, "pos_txt": None, "attn_mask": None}
    r = torch.randn(1, 5, 96, device=device, requires_grad=True)
    mask_logits = torch.randn(5, L, device=device, requires_grad=True)
    bias = torch.nn.functional.logsigmoid(mask_logits).clamp(min=-10)[None, None]
    out = r
    for j in (1, 2):
        out = core.region_forward(j, out, (x, y), ctx, bias)
    out.square().mean().backward()
    assert r.grad is not None and r.grad.abs().sum() > 0
    assert mask_logits.grad is not None and mask_logits.grad.abs().sum() > 0
    assert all(p.grad is None for p in core.parameters())
    print("gradients reach region tokens and the bias only: ok")


def check_mask_head_tokens():
    head = MaskEmbedHead(96, 32, num_layers=1).to(device)
    feats = {6: torch.randn(48, 96, device=device)}
    w = torch.rand(7, 48, device=device)
    concepts = torch.randn(5, 32, device=device)
    variant_class = torch.arange(5, device=device)
    a = head.logits(feats, w, concepts, variant_class, 5)
    pooled = {6: (w @ feats[6]) / w.sum(-1, keepdim=True)}
    b = head.logits(None, None, concepts, variant_class, 5, tokens=pooled)
    assert (a - b).abs().max().item() < 1e-5
    assert a.shape == (7, 5)
    print("mask head on tokens == pooling path: ok")


def check_region_rope():
    core = tiny_core(1)
    block = core.patch_blocks[0]
    hw = (8, 6)
    L = hw[0] * hw[1]
    pos = core.fetch_pos(*hw, device)
    onehot = torch.eye(L, device=device)
    rope = core.region_rope(onehot, hw)
    assert rope.shape == pos.shape, (rope.shape, pos.shape)
    assert (rope - pos).abs().max().item() < 1e-5, "centroid RoPE of a one-hot mask != the patch RoPE"
    # Centroid of a two-patch mask lies between them.
    two = torch.zeros(1, L, device=device)
    two[0, [0, 2]] = 1.0
    assert (core.region_rope(two, hw)[0] - pos[1]).abs().max().item() < 1e-5

    x, y, c, _ = _block_inputs(L=L)
    with torch.no_grad():
        x_out, _ = block(x, y, c, pos, None, None)
        for j in (0, 13, L - 1):
            bias = torch.zeros(1, 1, 1, L, device=device)
            bias[..., j] = float("-inf")
            r = block.region_forward(
                x[:, j:j + 1], x, y, c, pos, None, None, bias, pos_region=rope[j:j + 1]
            )
            err = (r[0, 0] - x_out[0, j]).abs().max().item()
            assert err < 1e-4, (j, err)
    print("region RoPE at mask centroids: ok")


def check_learned_bias():
    for detach in (False, True):
        dec = MaskObjectnessDecoder(in_channels=32, embed_channels=16, mlp_channels=24).to(device)
        dec.enable_attn_bias(num_layers=2, num_heads=4, mlp_channels=24, mlp_num_layers=3, detach_inputs=detach)
        q = torch.randn(2, 7, 32, device=device, requires_grad=True)
        x = torch.randn(2, 32, 8, 6, device=device)
        m, c, f = dec(q, x, with_bias=True)
        assert m.shape == (2, 7, 8, 6) and c.shape == (2, 7, 2), (m.shape, c.shape)
        assert f.shape == (2, 2, 4, 7, 8, 6), f.shape
        b = f.full()
        assert b.shape == f.shape and b.dtype == torch.bfloat16, (b.shape, b.dtype)
        assert b.abs().max().item() == 0.0, "the learned bias must start at 0"
        assert dec(q, x)[2] is None
        (b.float().square().sum() + (b.float() * torch.randn(b.shape, device=device)).sum()).backward()
        assert dec.attn_mlp.layers[-1].weight.grad.abs().sum() > 0, "no gradient into the bias branch"
        # The query MLP only gets bias gradients when not detached (at init the
        # zero last layer blocks them anyway, so check after a step).
        with torch.no_grad():
            dec.attn_mlp.layers[-1].weight.normal_(0, 0.1)
        q.grad = None
        dec.zero_grad()
        _, _, f = dec(q, x, with_bias=True)
        # Matched queries only, per image: the same values as the full bias, and
        # close to the fp32 product (bf16 rounding only).
        idx = torch.tensor([5, 0, 3], device=device)
        sel = f.bias(1, idx)
        assert sel.shape == (2, 4, 3, 8, 6) and sel.dtype == torch.bfloat16, (sel.shape, sel.dtype)
        assert torch.equal(sel, f.full()[1][:, :, idx])
        with torch.no_grad():
            qe = dec.query_mlp(q)
            pe = dec.attn_mlp(x).reshape(2, 2, 4, dec.embed_channels, 8, 6)
            ref = torch.einsum("bqc,blnchw->blnqhw", qe.float(), pe.float())
        rel = (f.full().float() - ref).abs().max() / ref.abs().max()
        assert rel < 2e-2, f"bf16 bias deviates from fp32 by {rel:.3g} (relative)"
        sel.float().sum().backward()
        has = dec.query_mlp.layers[0].weight.grad is not None and dec.query_mlp.layers[0].weight.grad.abs().sum() > 0
        assert has != detach, f"detach_inputs={detach} but query-MLP gradient present={has}"
    print("learned attention bias branch: ok")


if __name__ == "__main__":
    check_block_input_cache()
    check_region_equals_image_stream()
    check_bias_restricts()
    check_gradients()
    check_mask_head_tokens()
    check_region_rope()
    check_learned_bias()
    print("all region-token checks passed")
