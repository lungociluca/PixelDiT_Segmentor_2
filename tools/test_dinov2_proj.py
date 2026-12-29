"""CPU end-to-end check of MASK_HEAD.FEATURE_SPACE "dinov2_proj", without any download:
the real SAN (built from configs/talk2dino_dinov2_proj.yaml) on a small random PixelDiT,
a shallow random DINOv2 as the target and coloured shapes as images.

  1. initialising from the REPA projector keeps its function under the input scaling;
  2. tools/fit_dino_projector.py runs, beats the constant prediction on held-out images,
     and an interrupted run finishes with --resume;
  3. its checkpoint loads into the model with nothing missing, psi and the masks are
     intact, and the segmentation is psi's per-patch / per-mask argmax on projected tokens;
  4. a checkpoint without projector, another block or another noise level is refused.

    python tools/test_dinov2_proj.py [Talk2DINO/weights/vitb_mlp_infonce.pth]
"""
import os
import sys
import tempfile

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PSI = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else None
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import t2i.config as local_config  # noqa: E402

local_config.device = "cpu"
local_config.label_json_overrides = {}  # class names from the registered datasets, not from t2i/catseg_configs
import san.model.san as san_module  # noqa: E402
from detectron2.checkpoint import DetectionCheckpointer  # noqa: E402
from detectron2.modeling import build_model  # noqa: E402

import fit_dino_projector as fit  # noqa: E402
from san.model.dino_projector import DinoProjector  # noqa: E402
from san.model.text_cache import class_cache_settings, save_class_cache, save_prompt_cache  # noqa: E402

CONFIG = os.path.join(ROOT, "configs", "talk2dino_dinov2_proj.yaml")
SIZE = 128
OPTS = ["INPUT.MIN_SIZE_TEST", str(SIZE), "MODEL.CONCEPT.MASK_HEAD.WINDOW", str(SIZE),
        "MODEL.CONCEPT.MASK_HEAD.WINDOW_STRIDE", str(SIZE // 2), "MODEL.DEVICE", "cpu",
        "MODEL.CONCEPT.MASK_HEAD.DINOV2_SIZE", "112"]


def refused(fn, text):
    try:
        fn()
    except RuntimeError as e:
        assert text in str(e), e
        return
    raise AssertionError(f"not refused: {text}")


def test_init_from_repa():
    torch.manual_seed(0)
    p = DinoProjector(20, 8, 16)
    repa = torch.nn.Sequential(*[type(m)(m.in_features, m.out_features) if isinstance(m, torch.nn.Linear) else m
                                 for m in p.net])
    p.in_mean.copy_(torch.randn(20) * 5)
    p.in_std.copy_(torch.rand(20) * 100 + 0.1)
    p.init_from_repa(repa)
    x = torch.randn(3, 7, 20) * p.in_std + p.in_mean
    assert torch.allclose(p(x), repa(x), rtol=1e-3, atol=1e-3)
    print("init from the REPA projector: same function: ok")


def fake_files(d):
    """A small random PixelDiT checkpoint and its config, text caches, stage-1 weights, images."""
    with open(os.path.join(ROOT, san_module.DIFFUSION_CONFIG)) as f:
        conf = yaml.safe_load(f)
    conf["model"]["extra"].update(hidden_size=96, num_groups=4)
    san_module.DIFFUSION_CONFIG = os.path.join(d, "pixeldit.yaml")
    with open(san_module.DIFFUSION_CONFIG, "w") as f:
        yaml.safe_dump(conf, f)
    os.makedirs(os.path.join(d, "t2i"))
    os.chdir(d)  # the checkpoint and cache paths are relative

    cfg = fit.build_cfg(CONFIG, OPTS)
    c = cfg.MODEL.CONCEPT
    torch.manual_seed(0)
    settings = class_cache_settings(c.MASK_HEAD.CLIP_MODEL, c.MASK_HEAD.CLIP_PRETRAINED, list(c.TEMPLATES),
                                    c.CLEAN_NAMES, c.SPLIT_SYNONYMS)
    vocabs = {}
    for name in cfg.DATASETS.TRAIN + cfg.DATASETS.TEST:
        labels = san_module.get_dataset_labels(name)
        vocabs[name] = (labels, torch.randn(len(labels), 512) * 0.4, torch.arange(len(labels)))
    save_class_cache(c.MASK_HEAD.TEXT_CACHE, settings, vocabs)
    save_prompt_cache(cfg.MODEL.PIXELDIT.PROMPT_CACHE, san_module.pixeldit_text_encoder_name(), "",
                      torch.randn(1, 1, 300, 2304), torch.ones(1, 300, dtype=torch.long), 1)
    # A first build writes the random PixelDiT weights that get_model then "loads".
    real_load = torch.load
    torch.load = lambda f, *a, **k: {"state_dict": {}} if str(f).endswith("pixeldit_t2i_v1.pth") else real_load(f, *a, **k)
    try:
        open("t2i/pixeldit_t2i_v1.pth", "w").close()
        model = build_model(cfg)
    finally:
        torch.load = real_load
    sd = model.state_dict()
    torch.save({"state_dict": {k[6:]: v for k, v in sd.items() if k.startswith("model.")}}, "t2i/pixeldit_t2i_v1.pth")
    # Stage 1 has neither a mask head nor a projector.
    torch.save({"model": {k: v for k, v in sd.items() if not k.startswith(("mask_head.", "dino_projector."))}}, "stage1.pth")
    psi = {"linear_layer.weight": torch.randn(768, 512) * 0.05, "linear_layer.bias": torch.zeros(768),
           "hidden_layers.0.weight": torch.randn(768, 768) * 0.05, "hidden_layers.0.bias": torch.zeros(768)}
    torch.save(psi, "psi.pth")
    os.makedirs("images")
    rng = np.random.default_rng(0)
    for i in range(40):
        img = np.full((150, 200, 3), rng.integers(0, 256, 3), np.uint8)
        for _ in range(5):
            p, q = (tuple(int(v) for v in rng.integers(0, 200, 2)) for _ in range(2))
            cv2.rectangle(img, p, q, tuple(int(v) for v in rng.integers(0, 256, 3)), -1)
        cv2.imwrite(f"images/{i:03d}.jpg", img)
    return PSI or "psi.pth"


def run_fit(out, psi, *extra):
    sys.argv = ["fit", "--config-file", CONFIG, "--image-root", "images", "--stage1-weights", "stage1.pth", "--psi", psi,
                "--output", out, "--val-images", "8", "--stats-images", "8", "--warmup-steps", "5", "--num-workers", "0",
                "--eval-period", "30", *extra, *OPTS]
    fit.main()
    return torch.load(os.path.join(out, "model_final.pth"), weights_only=True)["model"]


def test_fit_and_inference():
    create = timm.create_model
    timm.create_model = lambda name, pretrained=False, **k: (
        torch.manual_seed(5), create(name, pretrained=False, **dict(k, **({"depth": 1} if "dinov2" in name else {}))))[1]
    psi_path = fake_files(tempfile.mkdtemp())
    full = run_fit("full", psi_path, "--steps", "60")
    import json

    hist = json.load(open("full/metrics.json"))
    assert [h["step"] for h in hist] == [0, 30, 60]
    print({k: [round(h[k], 3) for h in hist] for k in ("cos", "cos_const", "agree", "agree_const")})
    assert hist[-1]["cos"] > hist[0]["cos"] and hist[-1]["cos"] > hist[-1]["cos_const"], hist
    print("fit on frozen PixelDiT tokens: ok")

    # Interrupt after step 30 (the learning-rate schedule still spans 60 steps), then resume.
    real, calls = fit.evaluate, []

    def stop_after_30(*a):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*a)

    fit.evaluate = stop_after_30
    try:
        run_fit("part", psi_path, "--steps", "60")
        raise AssertionError("not interrupted")
    except KeyboardInterrupt:
        pass
    fit.evaluate = real
    part = run_fit("part", psi_path, "--steps", "60", "--resume")
    assert [h["step"] for h in json.load(open("part/metrics.json"))] == [0, 30, 60]
    # Crops / noise are drawn afresh after a resume, so close, not equal.
    assert abs(json.load(open("part/metrics.json"))[-1]["cos"] - hist[-1]["cos"]) < 0.05
    assert set(part) == set(full)
    print("interrupt + --resume: ok")

    timm.create_model = create  # inference must not need DINOv2
    stage1 = torch.load("stage1.pth", weights_only=True)["model"]
    psi = {k: v.float() for k, v in torch.load(psi_path, map_location="cpu", weights_only=True).items()}
    assert all(torch.equal(full[k], v) for k, v in stage1.items()), "stage-1 weights changed"
    img = torch.randint(0, 256, (3, SIZE, SIZE + 64), dtype=torch.uint8)
    inp = [{"image": img, "height": 75, "width": 112, "file_name": "x", "dataset_name": "ade20k_sem_seg_val"}]
    for dense in (True, False):
        cfg = fit.build_cfg(CONFIG, OPTS + ["MODEL.CONCEPT.MASK_HEAD.DENSE_BASELINE", str(dense)])
        model = build_model(cfg).eval()
        assert model._dinov2 is None
        DetectionCheckpointer(model).load("full/model_final.pth")
        sd = model.state_dict()
        assert set(sd) == set(full) and all(torch.allclose(sd[k].float(), full[k].float()) for k in sd)
        name = model._dataset_name(inp)
        with torch.no_grad():
            seg = model(inp)[0]["sem_seg"]
            assert seg.shape == (len(model.class_labels[name]), 75, 112) and torch.isfinite(seg).all()
            # psi exactly as Talk2DINO applies it
            t = model.concept_embs[name]
            t = (t @ psi["linear_layer.weight"].T + psi["linear_layer.bias"]).tanh()
            t = F.normalize(t @ psi["hidden_layers.0.weight"].T + psi["hidden_layers.0.bias"], dim=-1)
            x = img[None].float() / 255 * 2 - 1
            _, masks, out = model.call_model(x, name)
            feats = out["features"][6][0]
            if dense:
                got = model._dense_head_probs(out, name)[0].flatten(1).T
                want = F.normalize(feats, dim=-1) @ t.T
            else:
                w = model.mask_head_weights(masks[-1], out["hw"])[0]
                got = model._head_logits(out, 0, w, name)
                want = F.normalize((w @ F.normalize(feats, dim=-1)) / w.sum(-1, keepdim=True), dim=-1) @ t.T
            scale = (got * want).sum() / (want * want).sum()
            assert torch.allclose(got, want * scale, atol=2e-2) and 14 < scale < 14.6, scale
    print("model_final.pth: loads completely; dense and per-mask classes are psi on projected tokens: ok")

    refused(lambda: build_loaded("stage1.pth", [])(inp), "no fitted projector")
    refused(lambda: build_loaded("full/model_final.pth", ["MODEL.CONCEPT.MASK_HEAD.LAYERS", "[4]"])(inp), "fitted on PixelDiT block 6")
    refused(lambda: build_loaded("full/model_final.pth", ["MODEL.CONCEPT.TIMESTEP", "0.2"])(inp), "noise level 0.4")
    print("unfitted / mismatched projector refused: ok")


def build_loaded(weights, opts):
    model = build_model(fit.build_cfg(CONFIG, OPTS + opts)).eval()
    DetectionCheckpointer(model).load(weights)
    return torch.no_grad()(model)


if __name__ == "__main__":
    test_init_from_repa()
    test_fit_and_inference()
    print("all dinov2_proj checks passed")
