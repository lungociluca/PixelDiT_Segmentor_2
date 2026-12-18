"""Checks for caption training (MODEL.CONCEPT.CAPTIONS), without the PixelDiT
checkpoint or the COCO data (tiny random model, fake COCO folder, CPU or GPU).

Run from the repo root:  python tools/smoke_test_captions.py
It checks:
  1. SELECT "own" + the loss reproduce Talk2DINO's max_score similarity and
     InfoNCE (its compute_similarity / compute_contrastive_loss, re-typed here);
  2. same-image pairs are not negatives, the queue is FIFO and adds negatives;
  3. candidate selection: top-K by objectness, small / unconfident masks invalid;
  4. the dataset registration + CaptionDatasetMapper + train_net's loader on a
     fake COCO folder, and the caption cache round trip / checks, and
     tools/precompute_caption_embeddings.py end to end (random CLIP weights);
  5. a caption step through SAN with real region tokens on a tiny PixelDiT and
     the side adapter's learned bias: the candidates are exactly the embeddings
     the classifier uses at inference, gradients reach psi only (and the bias
     branch with TRAIN_ATTN_BIAS), the queue fills, and the loss goes down.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Fake datasets root, before `san` registers the datasets.
TMP = tempfile.mkdtemp(prefix="caption_smoke_")
os.environ["DETECTRON2_DATASETS"] = TMP
os.environ.pop("COCO_CAPTIONS_DIR", None)

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

import t2i.config as local_config  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
local_config.device = device
torch.manual_seed(0)
np.random.seed(0)

from detectron2.structures import ImageList  # noqa: E402

from san.model.caption_alignment import (  # noqa: E402
    CaptionQueue,
    caption_infonce,
    caption_similarities,
    select_caption_candidates,
)
from san.model.concept_classifier import MaskEmbedHead  # noqa: E402
from san.model.text_cache import caption_cache_settings, load_caption_cache, save_caption_cache  # noqa: E402


# --------------------------------------------------------------------------- 1
def talk2dino_max_score(text, visual):
    """Talk2DINO src/model.py ProjectionLayer.compute_similarity, 'max_score'."""
    sims = torch.einsum("ik,ijk->ij", text, visual)
    sims = sims.softmax(dim=-1)
    index = sims.argmax(dim=-1).view(-1, 1, 1).expand(-1, 1, visual.shape[-1])
    visual = torch.gather(visual, 1, index).squeeze(1)
    return text @ visual.transpose(1, 0)


def talk2dino_infonce(scores, logit_scale):
    """Talk2DINO src/loss.py compute_contrastive_loss 'infonce', without its final
    division by batch_size**2 (a constant factor)."""
    logits_per_image = logit_scale * scores
    labels = torch.arange(scores.shape[0])
    return (F.cross_entropy(logits_per_image, labels) + F.cross_entropy(logits_per_image.t(), labels)) / 2


def check_matches_talk2dino():
    B, K, D = 6, 5, 16
    text = F.normalize(torch.randn(B, D), dim=-1)
    cands = F.normalize(torch.randn(B, K, D), dim=-1)
    valid = torch.ones(B, K, dtype=torch.bool)
    ours, pick = caption_similarities(text, cands, valid, "own", own_text=text)
    ref = talk2dino_max_score(text, cands)
    assert torch.allclose(ours, ref, atol=1e-6), (ours - ref).abs().max()
    loss, _ = caption_infonce(ours, B, torch.arange(B), 1 / 0.07)
    assert torch.allclose(loss, talk2dino_infonce(ref, 1 / 0.07), atol=1e-6)
    # Invalid candidates are never picked.
    valid[:, 0] = False
    _, pick = caption_similarities(text, cands, valid, "own", own_text=text)
    assert (pick != 0).all()
    # "max": per pair maximum over the valid candidates.
    s, _ = caption_similarities(text, cands, valid, "max")
    full = torch.einsum("td,ikd->tik", text, cands)[:, :, 1:].max(-1).values
    assert torch.allclose(s, full, atol=1e-6)
    print("own selection + InfoNCE == Talk2DINO max_score / infonce: ok")


# --------------------------------------------------------------------------- 2
def check_masking_and_queue():
    N, b = 7, 3
    sims = torch.randn(N, N)
    ids = torch.tensor([0, 1, 2, 0, 3, 4, 1])   # queue holds other captions of images 0 and 1
    loss, _ = caption_infonce(sims, b, ids, 10.0)
    sims2 = sims.clone()
    sims2[0, 3] = sims2[3, 0] = 50.0           # same image 0: must not count
    sims2[1, 6] = sims2[6, 1] = 50.0
    loss2, _ = caption_infonce(sims2, b, ids, 10.0)
    assert torch.allclose(loss, loss2), (loss, loss2)
    sims3 = sims.clone()
    sims3[0, 4] = 50.0                         # a real negative: must count
    loss3, _ = caption_infonce(sims3, b, ids, 10.0)
    assert loss3 > loss + 1.0

    q = CaptionQueue(5)
    assert q.get() is None
    for step in range(3):
        q.push(torch.full((2, 4, 8), float(step)), torch.ones(2, 4, dtype=torch.bool),
               torch.zeros(2, 6), torch.tensor([2 * step, 2 * step + 1]))
    c, v, r, i = q.get()
    assert len(q) == 5 and i.tolist() == [4, 5, 2, 3, 0], i.tolist()   # newest first, oldest dropped
    assert c[0, 0, 0] == 2 and c[-1, 0, 0] == 0
    assert CaptionQueue(0).get() is None
    print("same-image pairs masked, FIFO queue: ok")


# --------------------------------------------------------------------------- 3
def check_candidates():
    weights = torch.zeros(1, 6, 10)
    weights[0, 0, :5] = 1      # big, obj 0.9
    weights[0, 1, :1] = 0.5    # tiny (area 0.5), obj 0.99
    weights[0, 2, :4] = 1      # big, obj 0.3
    weights[0, 3, :] = 1       # big, obj 0.6
    weights[0, 4, :3] = 1      # big, obj 0.05
    obj = torch.tensor([[0.9, 0.99, 0.3, 0.6, 0.05, 0.0]])
    idx, valid = select_caption_candidates(weights, obj, top_k=4, min_objectness=0.2, min_area=1.0)
    assert idx[0].tolist() == [0, 3, 2, 4], idx       # tiny mask ranked after the big ones
    assert valid[0].tolist() == [True, True, True, False], valid
    idx, valid = select_caption_candidates(weights, obj, top_k=2, min_objectness=0.95)
    assert valid[0].tolist() == [True, False]          # the best is always kept
    idx, _ = select_caption_candidates(weights, obj, top_k=99)
    assert idx.shape == (1, 6)
    print("candidate selection: ok")


# --------------------------------------------------------------------------- 4
def make_fake_coco(n_images=6):
    import cv2

    img_dir = os.path.join(TMP, "coco", "train2017")
    cap_dir = os.path.join(TMP, "coco_caps")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(cap_dir, exist_ok=True)
    images, anns = [], []
    ann_id = 100
    for k in range(n_images):
        h, w = (120, 160) if k % 2 else (150, 100)
        name = f"{k + 1:012d}.jpg"
        cv2.imwrite(os.path.join(img_dir, name), np.random.randint(0, 255, (h, w, 3), dtype=np.uint8))
        images.append({"id": k + 1, "file_name": name, "height": h, "width": w})
        for c in range(5 if k else 0):   # image 1 has no caption: skipped
            anns.append({"id": ann_id, "image_id": k + 1, "caption": f"A photo  of thing {k}\nnumber {c}. "})
            ann_id += 1
    with open(os.path.join(cap_dir, "captions_train2017.json"), "w") as f:
        json.dump({"images": images, "annotations": anns}, f)
    return anns


def caption_cfg(*opts):
    from detectron2.config import get_cfg
    from detectron2.projects.deeplab import add_deeplab_config

    from san import add_san_config

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_san_config(cfg)
    cfg.merge_from_file(os.path.join(
        ROOT, "configs", "san_pixeldit_6blocks_region_learned_bias_joint_246_talk2dino_noimgproj_infonce_captions.yaml"
    ))
    cfg.merge_from_list(list(opts))
    return cfg


def check_data():
    from detectron2.data import DatasetCatalog

    from san import CaptionDatasetMapper

    anns = make_fake_coco()
    dicts = DatasetCatalog.get("coco_2017_train_captions")
    assert len(dicts) == 5 and all(len(d["caption_ids"]) == 5 for d in dicts), [len(d["caption_ids"]) for d in dicts]
    by_img = {d["image_id"]: set(d["caption_ids"]) for d in dicts}
    for crop in ("center", "random"):
        cfg = caption_cfg("MODEL.CONCEPT.CAPTIONS.IMAGE_SIZE", "64", "MODEL.CONCEPT.CAPTIONS.CROP", crop)
        mapper = CaptionDatasetMapper(cfg)
        for d in dicts:
            out = mapper(d)
            assert out["image"].shape == (3, 64, 64) and out["image"].dtype == torch.uint8, out["image"].shape
            assert out["caption_id"] in by_img[out["image_id"]]
    # Center crop geometry: a 100 x 150 (w x h) image whose red channel is the row
    # index -> resized to 64 x 96, the crop keeps rows 16..79 of the resized image.
    import cv2
    ramp = np.zeros((150, 100, 3), dtype=np.uint8)
    ramp[..., 2] = np.linspace(0, 255, 150).astype(np.uint8)[:, None]    # BGR: red = row
    path = os.path.join(TMP, "ramp.png")
    cv2.imwrite(path, ramp)
    out = CaptionDatasetMapper(caption_cfg("MODEL.CONCEPT.CAPTIONS.IMAGE_SIZE", "64"))(
        {"file_name": path, "image_id": 7, "height": 150, "width": 100, "caption_ids": [1]}
    )
    red = out["image"][0, :, 32].float().numpy()
    expect = np.linspace(0, 255, 96)[16:80]
    assert np.abs(red - expect).max() < 6, np.abs(red - expect).max()

    # train_net's loader.
    sys.argv = [sys.argv[0]]
    import train_net

    cfg = caption_cfg(
        "MODEL.CONCEPT.CAPTIONS.IMAGE_SIZE", "64", "SOLVER.IMS_PER_BATCH", "3", "DATALOADER.NUM_WORKERS", "0"
    )
    batch = next(iter(train_net.Trainer.build_train_loader(cfg)))
    assert len(batch) == 3 and all(x["image"].shape == (3, 64, 64) for x in batch)

    # Caption cache: round trip, sorted lookup, settings check.
    path = os.path.join(TMP, "caps.pt")
    ids = torch.tensor([a["id"] for a in anns])[torch.randperm(len(anns))]
    embs = torch.randn(len(anns), 12)
    settings = caption_cache_settings("ViT-B-16", "openai")
    save_caption_cache(path, settings, "fake.json", ids, embs)
    got_ids, got_embs, src = load_caption_cache(path, settings)
    assert torch.equal(got_ids, ids.sort().values) and got_embs.dtype == torch.float16 and src == "fake.json"
    assert torch.allclose(got_embs.float(), embs[ids.argsort()], atol=1e-2)
    try:
        load_caption_cache(path, caption_cache_settings("ViT-L-14", "openai"))
        raise AssertionError("settings mismatch not detected")
    except ValueError:
        pass

    # tools/precompute_caption_embeddings.py, end to end, random CLIP weights (no download).
    cache = os.path.join(TMP, "clip_caps.pt")
    cmd = [
        sys.executable, os.path.join(ROOT, "tools", "precompute_caption_embeddings.py"),
        "--config-file", os.path.join(
            ROOT, "configs",
            "san_pixeldit_6blocks_region_learned_bias_joint_246_talk2dino_noimgproj_infonce_captions.yaml"),
        "--device", "cpu", "--batch-size", "7",
        "MODEL.CONCEPT.CAPTIONS.CACHE", cache, "MODEL.CONCEPT.MASK_HEAD.CLIP_PRETRAINED", "",
    ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=dict(os.environ))
    assert res.returncode == 0, res.stderr[-3000:]
    ids, embs, _ = load_caption_cache(cache, caption_cache_settings("ViT-B-16", ""))
    assert ids.tolist() == sorted(a["id"] for a in anns) and embs.shape == (len(anns), 512), embs.shape
    print("caption dataset, mapper, train loader, cache, precompute script: ok")


# --------------------------------------------------------------------------- 5
def tiny_san(train_attn_bias=False, queue=4, select="own", distill=0.0, text_dim=32, Q=10):
    """A SAN with the real caption / region-token code, a tiny random PixelDiT and
    side-adapter decoder, built without SAN.__init__ (no checkpoint)."""
    from san.model.san import SAN
    from san.model.side_adapter.pixeldit_side_adapter import MaskObjectnessDecoder
    from t2i.pixdit_core.pixeldit_t2i import PixDiT_T2I

    local_config.layer_count = 2
    core = PixDiT_T2I(hidden_size=96, num_groups=4, patch_depth=14, txt_embed_dim=32, txt_max_length=8).to(device)
    with torch.no_grad():
        for p in core.parameters():
            if p.dim() > 1:
                p.normal_(0, 0.05)
    core.requires_grad_(False).eval()

    san = SAN.__new__(SAN)
    nn.Module.__init__(san)
    san.model = nn.Module()
    san.model.core = core
    san.backbone_dtype = torch.float32
    san.mask_head_only, san.shared_pass, san.clip_text = True, True, True
    san.region_tokens, san.region_blocks, san.mask_head_layers = True, [2], [2]
    san.region_bias, san.region_bias_clamp, san.region_rope = "mask+learned", 20.0, "centroid"
    san.mask_head_text_anchor_weight = 0.0
    san.mask_head_clip_model, san.mask_head_clip_pretrained = "ViT-B-16", "openai"
    san.default_dataset = "train_ds"
    san.concept_embs = {"train_ds": torch.randn(5, text_dim, device=device)}
    san.concept_variant_class = {"train_ds": torch.arange(5, device=device)}
    san.concept_train_vocab = {}
    san.concept_synonym_reduce = "max"
    san.mask_head = MaskEmbedHead(96, text_dim, num_layers=1, text_proj="talk2dino", image_proj="none").to(device)
    # Side adapter stand-in: the real decoder (masks, objectness, learned bias) on
    # random per-pixel features; queries and features are fixed buffers.
    sa = nn.Module()
    sa.mask_decoder = MaskObjectnessDecoder(in_channels=32, embed_channels=16, mlp_channels=24)
    sa.mask_decoder.enable_attn_bias(num_layers=1, num_heads=4, mlp_channels=24, mlp_num_layers=3)
    with torch.no_grad():
        sa.mask_decoder.attn_mlp.layers[-1].weight.normal_(0, 0.1)   # a non-zero learned bias
    san.side_adapter_network = sa.to(device)

    cache = os.path.join(TMP, "san_caps.pt")
    save_caption_cache(cache, caption_cache_settings("ViT-B-16", "openai"), "fake",
                       torch.arange(1000, 1040), torch.randn(40, text_dim) * 3)
    san._setup_captions(
        {"enabled": True, "cache": cache, "top_k": 6, "min_objectness": 0.0, "min_area": 0.5,
         "select": select, "logit_scale": 1 / 0.07, "learn_logit_scale": False, "queue_size": queue,
         "loss_weight": 1.0, "train_attn_bias": train_attn_bias, "class_distill_weight": distill},
        ["train_ds"],
    )
    gen = torch.Generator().manual_seed(1)
    feats = torch.randn(8, 32, 4, 4, generator=gen).to(device)     # per-pixel side features, 8 images max
    queries = torch.randn(8, Q, 32, generator=gen).to(device)
    y = torch.randn(1, 8, 32, generator=gen).to(device)

    def call_model(image_tensor, dataset_name):
        B = image_tensor.shape[0]
        seg = {"feature_layers": [], "block_input_layers": san.region_blocks}
        with torch.no_grad():
            core(image_tensor, torch.full((B,), 0.4, device=device), y, segment_data=seg)
        mask_preds, class_logits, bias = san.side_adapter_network.mask_decoder(
            queries[:B], feats[:B], with_bias=True
        )
        assert tuple(mask_preds.shape[-2:]) == tuple(seg["hw"]), (mask_preds.shape, seg["hw"])
        concept_out = {"scores": None, "hw": seg["hw"], "features": {}, "keep": None,
                       "block_inputs": seg["block_inputs"], "block_ctx": seg["block_ctx"], "attn_bias": bias}
        return [class_logits.float()], [mask_preds.float()], concept_out

    san.call_model = call_model
    san.train()
    return san, call_model


def batch(n=3, offset=0):
    imgs = [torch.rand(3, 64, 64, device=device) * 2 - 1 for _ in range(n)]
    inputs = [{"caption_id": 1000 + offset + k, "image_id": 50 + offset + k} for k in range(n)]
    return inputs, ImageList.from_tensors(imgs, 16, pad_value=-1.0)


def check_san_caption_step():
    from detectron2.utils.events import EventStorage

    san, call_model = tiny_san()
    assert not san.side_adapter_network.training and not san.mask_head.training and san.training
    trainable = {n for n, p in san.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith("mask_head.text_proj.") for n in trainable), trainable

    inputs, images = batch(3)
    with EventStorage() as storage:
        losses = san.caption_train_forward(inputs, images)
        assert set(losses) == {"loss_caption"} and torch.isfinite(losses["loss_caption"]), losses
        losses["loss_caption"].backward()
        for n, p in san.named_parameters():
            has = p.grad is not None and p.grad.abs().sum() > 0
            assert has == (n in trainable), (n, has)
        assert len(san._caption_queue) == 3
        # Second batch: 3 current + 3 queued -> 5 negatives per caption.
        inputs2, images2 = batch(3, offset=3)
        san.caption_train_forward(inputs2, images2)
        assert storage.latest()["caption_negatives"][0] == 5.0
        assert len(san._caption_queue) == 4  # capped at QUEUE_SIZE

    # The candidates are the embeddings the classifier uses at inference
    # (_head_logits on all queries, sigmoid masks on the patch grid).
    with torch.no_grad():
        mask_logits, mask_preds, concept_out = call_model(images.tensor, "train_ds")
        cands, valid, _ = san._caption_candidates(images, mask_logits[-1], mask_preds[-1], concept_out)
        m = mask_preds[-1].sigmoid().flatten(2)
        obj = F.softmax(mask_logits[-1], -1)[..., :-1].sum(-1)
        idx, _ = select_caption_candidates(m, obj, san.caption_top_k, 0.0, san.caption_min_area)
        raw = san._caption_embeddings([1000, 1001], device)
        san.concept_embs["caps"] = raw
        san.concept_variant_class["caps"] = torch.arange(2, device=device)
        san.class_labels = {"caps": ["caption a", "caption b"]}
        for i in range(images.tensor.shape[0]):
            hl = san._head_logits(concept_out, i, m[i], "caps")            # (Q, 2) at inference
            cos = cands[i] @ san.mask_head.text_embeddings(raw).t()        # (K, 2) in caption training
            ref = hl[idx[i]] / san.mask_head.logit_scale.exp()
            assert torch.allclose(cos, ref, atol=1e-4), (cos - ref).abs().max()
    # Unknown caption id -> clear error.
    try:
        san._caption_embeddings([999999], device)
        raise AssertionError("missing caption not detected")
    except KeyError:
        pass

    # A few steps of Adam on psi lower the loss on a fixed batch (no queue).
    san, _ = tiny_san(queue=0)
    opt = torch.optim.Adam([p for p in san.parameters() if p.requires_grad], lr=1e-3)
    inputs, images = batch(6)
    with EventStorage():
        first = None
        for _ in range(40):
            loss = san.caption_train_forward(inputs, images)["loss_caption"]
            first = loss.item() if first is None else first
            opt.zero_grad()
            loss.backward()
            opt.step()
    assert loss.item() < 0.5 * first, (first, loss.item())

    # TRAIN_ATTN_BIAS: the learned-bias branch is trained too, nothing else of the side adapter.
    san, _ = tiny_san(train_attn_bias=True)
    inputs, images = batch(3)
    with EventStorage():
        san.caption_train_forward(inputs, images)["loss_caption"].backward()
    for n, p in san.named_parameters():
        has = p.grad is not None and p.grad.abs().sum() > 0
        expect = n.startswith("mask_head.text_proj.") or n.startswith("side_adapter_network.mask_decoder.attn_mlp.")
        assert has == expect, (n, has)

    # Class distillation: zero at the first step, positive once psi has moved; the
    # reference is a checkpointed buffer.
    san, _ = tiny_san(distill=1.0, select="max")
    assert "caption_class_ref" in san.state_dict() and "caption_distill_concepts" not in san.state_dict()
    opt = torch.optim.Adam([p for p in san.parameters() if p.requires_grad], lr=1e-2)
    with EventStorage():
        l0 = san.caption_train_forward(*batch(3))
        assert l0["loss_caption_class_distill"].abs().item() < 1e-6
        sum(l0.values()).backward()
        opt.step()
        l1 = san.caption_train_forward(*batch(3, offset=3))
    assert l1["loss_caption_class_distill"].item() > 1e-6
    print("SAN caption step (region tokens + learned bias, psi only, queue, inference-equal candidates): ok")


if __name__ == "__main__":
    check_matches_talk2dino()
    check_masking_and_queue()
    check_candidates()
    check_data()
    check_san_caption_step()
    print("all caption checks passed")
