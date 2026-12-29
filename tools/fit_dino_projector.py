"""Refit PixelDiT's REPA projector to DINOv2 with registers, for Talk2DINO's released psi.

PixelDiT stays frozen. For random crops of unlabelled images, a small MLP learns to map
every PixelDiT token after block MASK_HEAD.LAYERS (image noised to CONCEPT.TIMESTEP, the
pass used at inference) to the DINOv2 patch feature at the same place:

    loss = 1 - cos(projector(PixelDiT token), DINOv2 token)

The target is SAN.dinov2_tokens, i.e. exactly what the control experiment
(configs/talk2dino_dinov2_control.yaml) classifies, so that experiment is the upper
bound of this one. Crops are as large as the evaluation windows (MASK_HEAD.WINDOW).

    python tools/fit_dino_projector.py --config-file configs/talk2dino_dinov2_proj.yaml \\
        --image-root datasets/coco/train2017 --stage1-weights output_talk2dino_stage1/model_final.pth \\
        --psi ../Talk2DINO/weights/vitb_mlp_infonce.pth --output output_dinov2_proj

Writes <output>/projector_last.pth at every evaluation (for --resume) and, at the end,
<output>/model_final.pth = stage-1 checkpoint + projector + psi, for train_net.py --eval-only.

Logged on held-out images, before and during the fit:
  cos          mean cosine with the DINOv2 tokens
  cos_const    the same for the best constant vector: what cos is worth without looking
  agree        % of patches given the same COCO-Stuff class by psi on projected PixelDiT
               tokens as on real DINOv2 tokens (this is what the segmentation depends on)
  agree_const  the same when always answering the most frequent class
"""
import argparse
import glob
import json
import logging
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from detectron2.data import detection_utils as utils  # noqa: E402
from detectron2.data import transforms as T  # noqa: E402
from detectron2.modeling import build_model  # noqa: E402

import san  # noqa: E402,F401  (registers the datasets and the SAN meta-architecture)
from make_talk2dino_checkpoint import merge  # noqa: E402
from train_talk2dino import build_cfg, cosine_lr  # noqa: E402

logger = logging.getLogger("fit_dino_projector")


class Crops(torch.utils.data.Dataset):
    """Images resized as at test time, then cropped to size x size (random crop and
    flip, or the centre crop) -> (3, size, size) in [-1, 1]."""

    def __init__(self, files, cfg, size, train):
        self.files, self.fmt, self.size, self.train = files, cfg.INPUT.FORMAT, size, train
        self.aug = T.ResizeShortestEdge(max(cfg.INPUT.MIN_SIZE_TEST, size), cfg.INPUT.MAX_SIZE_TEST, "choice")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, k):
        img = utils.read_image(self.files[k], format=self.fmt)
        img = torch.as_tensor(self.aug.get_transform(img).apply_image(img).copy()).permute(2, 0, 1)
        s, room = self.size, [n - self.size for n in img.shape[-2:]]
        if min(room) < 0:  # extreme aspect ratio cut by MAX_SIZE_TEST
            img = F.pad(img, (0, max(0, -room[1]), 0, max(0, -room[0])))
            room = [max(0, r) for r in room]
        top, left = (int(torch.randint(r + 1, ())) if self.train else r // 2 for r in room)
        img = img[:, top:top + s, left:left + s]
        if self.train and torch.rand(()) < 0.5:
            img = img.flip(-1)
        return img.float() / 255.0 * 2 - 1


@torch.no_grad()
def tokens(model, x, train):
    """(raw PixelDiT tokens, DINOv2 tokens) of the clean crops x, both (B, h*w, C) fp32."""
    layer, t = model.mask_head_layers[0], model.concept_timestep
    seg = {"feature_layers": [layer]}
    model._run_backbone(model._noised(x, train), seg, timestep=t if t > 0 else None)
    return seg["features"][layer].float(), model.dinov2_tokens(x, seg["hw"])


@torch.no_grad()
def input_stats(model, loader):
    """Per-channel mean and std of the raw tokens over the loader's images."""
    n, s1, s2 = 0, 0.0, 0.0
    for x in loader:
        raw = tokens(model, x.to(model.device), True)[0].flatten(0, 1).double()
        n, s1, s2 = n + len(raw), s1 + raw.sum(0), s2 + (raw**2).sum(0)
    mean = s1 / n
    std = (s2 / n - mean**2).clamp(min=0).sqrt()
    return mean.float(), std.clamp(min=1e-3 * std.median()).float()


@torch.no_grad()
def evaluate(model, loader, dataset_name):
    """The metrics of the module docstring, on held-out crops with the evaluation noise."""
    _, variant_class, num_classes = model._concept_variants(dataset_name)

    def classes(tok):
        return model.mask_head.class_logits(
            tok, model.concept_embs[dataset_name], variant_class, num_classes, model.concept_synonym_reduce
        ).argmax(-1)

    n, cos, agree, mean, hist = 0, 0.0, 0.0, 0.0, torch.zeros(num_classes, device=model.device)
    for x in loader:
        raw, target = tokens(model, x.to(model.device), False)
        pred = F.normalize(model.dino_projector(raw), dim=-1).flatten(0, 1)
        target = F.normalize(target, dim=-1).flatten(0, 1)
        want = classes(target)
        n += len(want)
        cos += (pred * target).sum().item()
        agree += (classes(pred) == want).sum().item()
        mean = mean + target.sum(0)
        hist += torch.bincount(want, minlength=num_classes)
    return {
        "cos": cos / n, "cos_const": (mean / n).norm().item(),
        "agree": 100 * agree / n, "agree_const": 100 * hist.max().item() / n,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-file", required=True)
    ap.add_argument("--image-root", required=True, help="folder of .jpg images (no labels needed)")
    ap.add_argument("--stage1-weights", required=True, help="stage-1 checkpoint (masks) to add projector and psi to")
    ap.add_argument("--psi", required=True, help="Talk2DINO/weights/vitb_mlp_infonce.pth")
    ap.add_argument("--output", required=True)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=4, help="crops per step (each one is thousands of tokens)")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--init", choices=("repa", "random"), default="repa",
                    help="start from PixelDiT's REPA projector (only for its own block) or from scratch")
    ap.add_argument("--val-images", type=int, default=200, help="held out, never fitted on")
    ap.add_argument("--stats-images", type=int, default=64, help="images for the input mean / std")
    ap.add_argument("--eval-period", type=int, default=1000)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from <output>/projector_last.pth")
    ap.add_argument("opts", nargs=argparse.REMAINDER, help="config overrides (KEY VALUE ...)")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", force=True,
        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(args.output, "log.txt"))],
    )
    cfg = build_cfg(args.config_file, args.opts)
    mh = cfg.MODEL.CONCEPT.MASK_HEAD
    if mh.FEATURE_SPACE != "dinov2_proj":
        raise ValueError(f"MASK_HEAD.FEATURE_SPACE is {mh.FEATURE_SPACE!r}; use configs/talk2dino_dinov2_proj.yaml.")

    # Everything the final checkpoint needs is read first, so a wrong path fails now.
    stage1 = torch.load(args.stage1_weights, map_location="cpu", weights_only=False)
    psi = torch.load(args.psi, map_location="cpu", weights_only=True)
    merged = merge(stage1.get("model", stage1), psi)
    merged = {k: v for k, v in merged.items() if not k.startswith("dino_projector.")}
    del stage1

    files = sorted(glob.glob(os.path.join(args.image_root, "*.jpg")))
    if len(files) <= args.val_images:
        raise ValueError(f"{len(files)} .jpg images in {args.image_root!r}, need more than --val-images {args.val_images}.")
    g = torch.Generator().manual_seed(args.seed)
    files = [files[i] for i in torch.randperm(len(files), generator=g).tolist()]
    val_files, files = files[: args.val_images], files[args.val_images:]

    torch.manual_seed(args.seed)
    model = build_model(cfg).eval()
    model.mask_head.load_state_dict({k[10:]: v for k, v in merged.items() if k.startswith("mask_head.")})
    import timm

    teacher = timm.create_model(mh.DINOV2_MODEL, pretrained=True, num_classes=0, dynamic_img_size=True)
    proj = model.dino_projector
    if teacher.num_features != proj.out_dim:
        raise ValueError(f"{mh.DINOV2_MODEL} has {teacher.num_features}-d features, psi and the projector {proj.out_dim}-d.")
    model.__dict__["_dinov2"] = teacher.eval().requires_grad_(False)

    size = mh.WINDOW if mh.WINDOW > 0 else cfg.INPUT.MIN_SIZE_TEST
    layer, dataset_name = model.mask_head_layers[0], cfg.DATASETS.TRAIN[0]

    def loader(names, train, sampler=None):
        return torch.utils.data.DataLoader(
            Crops(names, cfg, size, train), batch_size=args.batch_size, sampler=sampler,
            num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
        )

    last = os.path.join(args.output, "projector_last.pth")
    state = torch.load(last, map_location="cpu", weights_only=True) if args.resume else None
    start = 0
    if state is not None:
        proj.load_state_dict(state["projector"])
        proj.check_fitted(layer, model.concept_timestep)
        start = state["step"]
    else:
        mean, std = input_stats(model, loader(files[: args.stats_images], True))
        proj.in_mean.copy_(mean)
        proj.in_std.copy_(std)
        logger.info(f"Input channels: std median {std.median():.3g}, max {std.max():.3g}; largest |mean| {mean.abs().max():.3g}")
        from_repa = args.init == "repa" and layer == model.model.core.repa_encoder_index
        if from_repa and not model.model.repa_missing_keys:
            proj.init_from_repa(model.model._repa_projector)
            logger.info("Projector initialised from PixelDiT's REPA projector")
        else:
            logger.info("Projector initialised at random")
        proj.fitted_on.copy_(torch.tensor([float(layer), model.concept_timestep]))

    proj.requires_grad_(True)
    opt = torch.optim.AdamW(proj.parameters(), lr=args.lr, weight_decay=0.0)
    if state is not None:
        opt.load_state_dict(state["optimizer"])
        logger.info(f"Resumed at step {start}")
    logger.info(
        f"PixelDiT block {layer}, noise {model.concept_timestep} -> {mh.DINOV2_MODEL}; {len(files)} images, "
        f"{len(val_files)} held out, {size}px crops, {sum(p.numel() for p in proj.parameters()) / 1e6:.1f}M parameters"
    )

    history_path = os.path.join(args.output, "metrics.json")
    history = []
    if state is not None and os.path.isfile(history_path):
        with open(history_path) as f:
            history = [h for h in json.load(f) if h["step"] <= start]

    def report(step):
        res = dict(step=step, **evaluate(model, loader(val_files, False), dataset_name))
        history.append(res)
        with open(history_path, "w") as f:
            json.dump(history, f, indent=1)
        logger.info(
            f"step {step} held out: cos {res['cos']:.3f} (constant {res['cos_const']:.3f}), "
            f"same class as DINOv2 {res['agree']:.1f}% (constant {res['agree_const']:.1f}%)"
        )

    if state is None:
        report(0)
    # The image order of all steps is fixed by the seed, so --resume goes on where it stopped.
    need, order = args.steps * args.batch_size, []
    while len(order) < need:
        order += torch.randperm(len(files), generator=g).tolist()
    t0 = time.time()
    batches = loader(files, True, sampler=order[start * args.batch_size: need])
    for step, x in enumerate(batches, start=start + 1):
        for group in opt.param_groups:
            group["lr"] = cosine_lr(step - 1, args.steps, args.warmup_steps, args.lr)
        raw, target = tokens(model, x.to(model.device, non_blocking=True), True)
        loss = 1 - F.cosine_similarity(proj(raw), target, dim=-1).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"step {step}: loss is {loss.item()}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == start + 1:
            logger.info(f"step {step}/{args.steps} loss {loss.item():.4f} ({(time.time() - t0) / (step - start):.2f} s/step)")
        if step % args.eval_period == 0 or step == args.steps:
            report(step)
            torch.save({"projector": proj.state_dict(), "optimizer": opt.state_dict(), "step": step}, last + ".tmp")
            os.replace(last + ".tmp", last)

    merged.update({f"dino_projector.{k}": v.detach().cpu() for k, v in proj.state_dict().items()})
    out = os.path.join(args.output, "model_final.pth")
    torch.save({"model": merged}, out)
    logger.info(f"Wrote {out} (stage-1 weights, refitted projector, Talk2DINO's psi)")


if __name__ == "__main__":
    main()
