"""Stage 2, step 3: Talk2DINO training of psi on image captions.

Talk2DINO (Barsellotti et al., arXiv:2411.19331) learns psi, a small MLP from
CLIP text embeddings into the frozen visual space, with a contrastive loss on
image-caption pairs. A caption is grounded by scoring it against several
candidate regions of its image and keeping the best (Talk2DINO's candidates are
the CLS attention heads). Here the candidates are the image's class-agnostic
stage-1 masks (the top-K by objectness, those under --min-objectness dropped,
the best one always kept), optionally plus the whole image:

  s(caption j, image b) = max_m cos(psi(t_j), v_bm)          (--pool max)
  loss = symmetric InfoNCE over the B x B caption-image logits, scale * s

v_bm is exactly what the mask head embeds at inference (cached by
tools/cache_mask_embeddings.py); with MASK_HEAD.IMAGE_PROJ "norm" nothing on the
vision side is trained (the learned layer weights only matter with several
MASK_HEAD.LAYERS). Each batch holds B distinct images with one random caption
each, so the other captions of an image are never its negatives.

    python tools/train_talk2dino.py \\
        --config-file configs/talk2dino_stage2_captions.yaml \\
        --mask-cache mask_cache/coco_train2017_stage1 \\
        --caption-cache text_cache/clip_vitb16_coco_captions_train2017.pt \\
        --stage1-weights output_talk2dino_stage1/model_final.pth \\
        --output output_talk2dino_stage2

Writes <output>/mask_head_final.pth (the mask head alone) and, with
--stage1-weights, <output>/model_final.pth: the stage-1 checkpoint with the
trained mask head added, ready for
    python train_net.py --eval-only --config-file configs/talk2dino_stage2_captions.yaml \\
        MODEL.WEIGHTS <output>/model_final.pth
"""
import argparse
import json
import logging
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from san.model.concept_classifier import MaskEmbedHead, caption_mil_scores, symmetric_infonce  # noqa: E402
from san.model.mask_cache import load_cache, load_meta  # noqa: E402
from san.model.text_cache import caption_cache_settings, load_caption_cache  # noqa: E402

logger = logging.getLogger("train_talk2dino")


def build_cfg(config_file, opts):
    from detectron2.config import get_cfg
    from detectron2.projects.deeplab import add_deeplab_config

    from san.config import add_san_config

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_san_config(cfg)
    cfg.merge_from_file(config_file)
    cfg.merge_from_list(opts)
    cfg.freeze()
    return cfg


def check_meta(meta, mh_cfg):
    """The cache must have been made with the mask-head settings being trained."""
    want = {
        "layers": sorted(int(k) for k in mh_cfg.LAYERS),
        "image_proj": mh_cfg.IMAGE_PROJ,
        "feature_space": mh_cfg.FEATURE_SPACE,
    }
    bad = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
    if bad:
        raise ValueError(f"Mask cache made with other settings than the config (cache, config): {bad}")


def build_head(mh_cfg, feat_dim, text_dim, num_layers):
    """The mask head exactly as SAN builds it (same parameter names and shapes),
    so its state dict drops into the SAN checkpoint as mask_head.*."""
    if mh_cfg.TEXT_PROJ == "frozen":
        raise ValueError("MASK_HEAD.TEXT_PROJ 'frozen' has no text projection to train on captions.")
    return MaskEmbedHead(
        feat_dim,
        text_dim,
        num_layers=num_layers,
        embed_dim=mh_cfg.EMBED_DIM,
        hidden_dim=mh_cfg.HIDDEN_DIM,
        text_proj=mh_cfg.TEXT_PROJ,
        init_logit_scale=mh_cfg.INIT_LOGIT_SCALE,
        dropout=mh_cfg.DROPOUT,
        image_proj=mh_cfg.IMAGE_PROJ,
    )


class CaptionIndex:
    """Captions grouped by image (rows of the mask cache)."""

    def __init__(self, caption_image_ids, cache_image_ids):
        row_of = {int(i): r for r, i in enumerate(cache_image_ids.tolist())}
        rows = torch.tensor([row_of.get(int(i), -1) for i in caption_image_ids.tolist()])
        keep = (rows >= 0).nonzero().squeeze(1)
        order = rows[keep].argsort(stable=True)
        self.caption = keep[order]                    # caption indices, grouped by row
        sorted_rows = rows[self.caption]
        n = cache_image_ids.numel()
        self.count = torch.bincount(sorted_rows, minlength=n)
        self.start = torch.cumsum(self.count, 0) - self.count
        self.dropped = int((rows < 0).sum())

    def sample(self, image_rows, generator=None):
        """One random caption index per image row."""
        cnt = self.count[image_rows]
        off = (torch.rand(image_rows.numel(), generator=generator) * cnt).long()
        return self.caption[self.start[image_rows] + off]

    def all_of(self, image_rows):
        """(caption indices, their position in image_rows) of every caption."""
        caps, owner = [], []
        for j, r in enumerate(image_rows.tolist()):
            s, c = int(self.start[r]), int(self.count[r])
            caps.append(self.caption[s:s + c])
            owner.append(torch.full((c,), j, dtype=torch.long))
        return torch.cat(caps), torch.cat(owner)


def candidates(head, cache, rows, device, min_objectness, use_global):
    """(B, M, D) unit-norm candidate embeddings and (B, M) validity of the
    images `rows`: their cached masks (+ the whole image)."""
    tok = cache["tokens"][rows].to(device, non_blocking=True).float()        # (B, K, L, C)
    B, K, L, C = tok.shape
    layers = cache["layers"]
    emb = head.token_embeddings(
        {l: tok[:, :, j].reshape(B * K, C) for j, l in enumerate(layers)}, prenormed=cache["prenormed"]
    ).view(B, K, -1)
    obj = cache["objectness"][rows].to(device).float()
    valid = obj >= min_objectness
    valid[:, 0] = True  # the most confident mask always competes
    if use_global:
        g = cache["global"][rows].to(device).float()                          # (B, L, C)
        ge = head.token_embeddings({l: g[:, j] for j, l in enumerate(layers)}, prenormed=cache["prenormed"])
        emb = torch.cat([emb, ge[:, None]], dim=1)
        valid = torch.cat([valid, torch.ones(B, 1, dtype=torch.bool, device=device)], dim=1)
    return emb, valid


@torch.no_grad()
def evaluate(head, cache, captions, index, rows, args, device):
    """Caption -> image and image -> caption retrieval among the held-out images
    (all their captions), with the training score (max over masks)."""
    head.eval()
    emb, valid = candidates(head, cache, rows, device, args.min_objectness, args.use_global)
    caps, owner = index.all_of(rows)
    txt = head.text_embeddings(captions[caps].to(device).float())
    sims = torch.cat([
        caption_mil_scores(txt[a:a + 1024], emb, valid, args.pool, args.tau)
        for a in range(0, txt.shape[0], 1024)
    ])                                                                         # (T, V)
    owner = owner.to(device)
    rank_t2i = (sims > sims.gather(1, owner[:, None])).sum(1)
    out = {f"t2i_R@{k}": 100.0 * (rank_t2i < k).float().mean().item() for k in (1, 5, 10)}
    # image -> caption: an image is right when any of its captions ranks first.
    best = sims.argmax(0)                                                      # (V,)
    out["i2t_R@1"] = 100.0 * (owner[best] == torch.arange(len(rows), device=device)).float().mean().item()
    # How often the whole image wins the max, and which masks win.
    if args.use_global:
        wins = 0
        for a in range(0, txt.shape[0], 1024):
            o = owner[a:a + 1024]
            s = torch.einsum("td,tmd->tm", txt[a:a + 1024], emb[o]).masked_fill(~valid[o], float("-inf"))
            wins += int((s.argmax(1) == emb.shape[1] - 1).sum())
        out["global_wins_%"] = 100.0 * wins / txt.shape[0]
    head.train()
    return out


def cosine_lr(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * p))


def merge_into_checkpoint(stage1_path, head_state, out_path, meta):
    ckpt = torch.load(stage1_path, map_location="cpu", weights_only=False)
    model = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    stale = [k for k in model if k.startswith("mask_head.")]
    for k in stale:
        del model[k]
    for k, v in head_state.items():
        model["mask_head." + k] = v
    torch.save({"model": model, "talk2dino": meta}, out_path)
    return len(stale)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--mask-cache", required=True)
    parser.add_argument("--caption-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stage1-weights", default="", help="stage-1 checkpoint to add the mask head to")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128, help="images (= captions) per step")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--top-k", type=int, default=0, help="masks per image (0 = all cached)")
    parser.add_argument("--min-objectness", type=float, default=0.5,
                        help="masks below this P(object) do not compete (the best one always does)")
    parser.add_argument("--use-global", action="store_true", help="the whole image is a candidate too")
    parser.add_argument("--pool", choices=("max", "lse"), default="max")
    parser.add_argument("--tau", type=float, default=0.05, help="temperature of --pool lse")
    parser.add_argument("--freeze-logit-scale", action="store_true",
                        help="same as MODEL.CONCEPT.MASK_HEAD.TRAIN_LOGIT_SCALE False")
    parser.add_argument("--val-images", type=int, default=1000, help="held out for retrieval monitoring")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="config overrides (KEY VALUE ...)")
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(args.output, "log.txt"))],
    )
    torch.manual_seed(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    device = torch.device(args.device)

    cfg = build_cfg(args.config_file, args.opts)
    mh = cfg.MODEL.CONCEPT.MASK_HEAD
    meta = load_meta(args.mask_cache)
    check_meta(meta, mh)
    cache = load_cache(args.mask_cache, args.top_k)
    cache["layers"] = meta["layers"]
    cache["prenormed"] = meta["prenormed"]
    capc = load_caption_cache(args.caption_cache, caption_cache_settings(mh.CLIP_MODEL, mh.CLIP_PRETRAINED))
    captions = capc["embs"]
    index = CaptionIndex(capc["image_ids"], cache["image_ids"])
    have = (index.count > 0).nonzero().squeeze(1)
    N, K, L, C = cache["tokens"].shape
    logger.info(
        f"{N} cached images ({K} masks x {L} layers x {C}), {have.numel()} with captions; "
        f"{index.caption.numel()} captions used, {index.dropped} without a cached image"
    )

    perm = have[torch.randperm(have.numel(), generator=g)]
    val_rows, train_rows = perm[: args.val_images], perm[args.val_images:]
    head = build_head(mh, C, captions.shape[1], L).to(device)
    if args.freeze_logit_scale or not mh.TRAIN_LOGIT_SCALE:
        logger.info(f"Logit scale fixed at {head.logit_scale.exp().item():.2f}")
        head.logit_scale.requires_grad_(False)
    params = [p for p in head.parameters() if p.requires_grad]
    logger.info(
        f"Trainable: {sum(p.numel() for p in params) / 1e6:.2f}M parameters "
        f"({[n for n, p in head.named_parameters() if p.requires_grad]})"
    )
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = train_rows.numel() // args.batch_size
    total = steps_per_epoch * args.epochs
    if total == 0:
        raise ValueError("Fewer training images than one batch.")

    run_meta = dict(vars(args), mask_cache_meta=meta, config=args.config_file)
    history = []
    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        order = train_rows[torch.randperm(train_rows.numel(), generator=g)]
        for b in range(steps_per_epoch):
            rows = order[b * args.batch_size:(b + 1) * args.batch_size]
            caps = index.sample(rows, g)
            for pg in opt.param_groups:
                pg["lr"] = cosine_lr(step, total, args.warmup_steps, args.lr)
            emb, valid = candidates(head, cache, rows, device, args.min_objectness, args.use_global)
            txt = head.text_embeddings(captions[caps].to(device).float())
            scores = caption_mil_scores(txt, emb, valid, args.pool, args.tau)          # (B, B)
            scale = head.logit_scale.exp().clamp(max=100.0)
            loss = symmetric_infonce(scale * scores)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % 50 == 0 or step == 1:
                with torch.no_grad():
                    acc = (scores.argmax(1) == torch.arange(len(rows), device=device)).float().mean().item()
                logger.info(
                    f"ep {epoch} step {step}/{total} loss {loss.item():.4f} in-batch t2i acc {100 * acc:.1f}% "
                    f"scale {scale.item():.2f} valid masks/img {valid.float().sum(1).mean().item():.1f} "
                    f"lr {opt.param_groups[0]['lr']:.2e} ({time.time() - t0:.0f}s)"
                )
        res = evaluate(head, cache, captions, index, val_rows, args, device) if val_rows.numel() else {}
        res["epoch"] = epoch
        history.append(res)
        logger.info(f"epoch {epoch} held-out retrieval ({val_rows.numel()} images): {res}")
        torch.save({"mask_head": head.state_dict(), "talk2dino": run_meta, "epoch": epoch},
                   os.path.join(args.output, "mask_head_last.pth"))

    head_state = {k: v.detach().cpu() for k, v in head.state_dict().items()}
    torch.save({"mask_head": head_state, "talk2dino": run_meta}, os.path.join(args.output, "mask_head_final.pth"))
    with open(os.path.join(args.output, "retrieval.json"), "w") as f:
        json.dump(history, f, indent=1)
    if args.stage1_weights:
        out = os.path.join(args.output, "model_final.pth")
        stale = merge_into_checkpoint(args.stage1_weights, head_state, out, run_meta)
        logger.info(f"Wrote {out} (stage-1 weights + trained mask head; {stale} old mask_head.* entries replaced)")


if __name__ == "__main__":
    main()
