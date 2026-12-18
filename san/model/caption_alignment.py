"""Caption-level training of the mask classifier's text side, after Talk2DINO
(Barsellotti et al., arXiv:2411.19331), on image-caption pairs (COCO Captions).

Talk2DINO aligns a projected CLIP caption embedding psi(t) with one of several
visual embeddings of the image (one per DINOv2 attention head: the patch tokens
averaged with that head's [CLS] attention). The head is the one whose embedding
is most similar to the image's own caption ("max_score"), and a symmetric
InfoNCE over the batch trains psi.

Here the candidates are the class-agnostic mask proposals of the side adapter:
each kept mask gives one embedding, exactly the one the classifier compares
with the class prompts at inference (the region token after the last
MASK_HEAD.LAYERS block, or the mask-pooled tokens without region tokens). The
caption picks its mask the way Talk2DINO's caption picks its head.

Everything here works on embeddings and is independent of PixelDiT; SAN builds
the candidates (SAN.caption_train_forward).
"""
from typing import Dict, Optional, Tuple

import torch
from torch.nn import functional as F


def select_caption_candidates(
    weights: torch.Tensor,
    objectness: torch.Tensor,
    top_k: int,
    min_objectness: float = 0.0,
    min_area: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The masks of every image that compete for its caption.

    weights:    (B, Q, P) mask weights in [0, 1] on the patch grid (sigmoid of
                the mask logits, padding excluded).
    objectness: (B, Q) P(object) of every query (1 - P(no object)).
    top_k:      candidates kept per image, by objectness (at most Q).
    min_objectness / min_area: a candidate below either (area = sum of its
                weights, in patches) is marked invalid. The best-ranked one is
                always valid, so every image has at least one candidate.
    Returns idx (B, K) query indices and valid (B, K) bool."""
    B, Q, _ = weights.shape
    k = max(1, min(int(top_k), Q))
    area = weights.sum(-1)                                     # (B, Q)
    big = area >= min_area
    # Masks that are too small rank after all the others, whatever their objectness.
    score = torch.where(big, objectness, objectness - 2.0)
    top = score.topk(k, dim=-1)
    idx = top.indices                                          # (B, K)
    valid = big.gather(1, idx) & (objectness.gather(1, idx) >= min_objectness)
    valid[:, 0] = True
    return idx, valid


def caption_similarities(
    text: torch.Tensor,
    cands: torch.Tensor,
    valid: torch.Tensor,
    select: str = "own",
    own_text: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Cosine similarities (T, I) between T captions and I images.

    text:  (T, D) unit-norm caption embeddings (after psi).
    cands: (I, K, D) unit-norm candidate embeddings per image; valid (I, K).
    select:
      "own": Talk2DINO's "max_score". Each image is represented by the candidate
             most similar to its own caption (own_text[i], the caption paired
             with image i), and every caption is compared with that candidate.
             The choice is an argmax: no gradient flows through it.
      "max": every (caption, image) pair takes its own best candidate.
    Returns (sims (T, I), pick (I,) the chosen candidate per image for "own",
    else None)."""
    if select == "own":
        if own_text is None:
            raise ValueError("caption_similarities: select 'own' needs own_text (I, D).")
        s_own = torch.einsum("id,ikd->ik", own_text.detach(), cands)
        s_own = s_own.masked_fill(~valid, float("-inf"))
        pick = s_own.argmax(dim=-1)                                       # (I,)
        chosen = cands[torch.arange(cands.shape[0], device=cands.device), pick]  # (I, D)
        return text @ chosen.t(), pick
    if select == "max":
        s = torch.einsum("td,ikd->tik", text, cands)
        s = s.masked_fill(~valid[None], float("-inf"))
        return s.max(dim=-1).values, None
    raise ValueError(f"MODEL.CONCEPT.CAPTIONS.SELECT must be 'own' or 'max', got {select!r}")


def caption_infonce(
    sims: torch.Tensor, num_current: int, image_ids: torch.Tensor, logit_scale
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Symmetric InfoNCE (Talk2DINO / CLIP) with extra negatives from a queue.

    sims: (N, N) similarities, row a = caption a, column b = image b; caption a
          belongs to image a. The first num_current entries are the current
          batch, the rest come from the queue (negatives only).
    caption -> image: the current captions over all N images.
    image -> caption: the current images over all N captions.
    Entries pairing two different samples of the same image (same image_id) are
    left out: they are not negatives.
    Returns (loss, {"t2i_acc", "i2t_acc"}) with the retrieval accuracies among
    the N candidates."""
    n = sims.shape[0]
    b = int(num_current)
    assert sims.shape == (n, n) and 0 < b <= n, (tuple(sims.shape), b)
    logits = sims * logit_scale
    same = image_ids[:, None] == image_ids[None, :]
    eye = torch.eye(n, dtype=torch.bool, device=sims.device)
    logits = logits.masked_fill(same & ~eye, float("-inf"))
    target = torch.arange(b, device=sims.device)
    t2i = logits[:b]                       # (b, N)
    i2t = logits[:, :b].t()                # (b, N)
    loss = 0.5 * (F.cross_entropy(t2i, target) + F.cross_entropy(i2t, target))
    with torch.no_grad():
        acc = {
            "t2i_acc": (t2i.argmax(-1) == target).float().mean().item(),
            "i2t_acc": (i2t.argmax(-1) == target).float().mean().item(),
        }
    return loss, acc


class CaptionQueue:
    """FIFO of past samples, used as extra negatives (MoCo-style).

    Holds, per image, its candidate embeddings (K, D) + validity, the raw text
    vector of its caption (before psi) and its image id. The raw captions are
    re-projected with the current psi at every step, so the text side of the
    queue is never stale; the image side is exact as long as nothing on it
    trains (CAPTIONS.TRAIN_ATTN_BIAS False). Not saved in checkpoints."""

    def __init__(self, size: int):
        self.size = int(size)
        self.cands = self.valid = self.raw = self.ids = None

    def __len__(self):
        return 0 if self.ids is None else int(self.ids.shape[0])

    def get(self):
        """(cands (N, K, D), valid (N, K), raw (N, Dt), ids (N,)) or None when empty."""
        if self.size <= 0 or self.ids is None:
            return None
        return self.cands, self.valid, self.raw, self.ids

    @torch.no_grad()
    def push(self, cands, valid, raw, ids):
        if self.size <= 0:
            return
        new = (cands.detach(), valid.detach(), raw.detach(), ids.detach())
        if self.ids is not None and self.cands.shape[1:] != new[0].shape[1:]:
            self.cands = self.valid = self.raw = self.ids = None  # K or D changed: start over
        if self.ids is None:
            self.cands, self.valid, self.raw, self.ids = new
        else:
            self.cands = torch.cat([new[0], self.cands])
            self.valid = torch.cat([new[1], self.valid])
            self.raw = torch.cat([new[2], self.raw])
            self.ids = torch.cat([new[3], self.ids])
        # Newest first; drop the oldest beyond `size`.
        self.cands, self.valid = self.cands[: self.size], self.valid[: self.size]
        self.raw, self.ids = self.raw[: self.size], self.ids[: self.size]
