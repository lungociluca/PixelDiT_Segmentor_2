"""Open-vocabulary mask classification from PixelDiT concept attention.

Training-free, after ConceptAttention (Helbling et al., arXiv:2502.04320):
every class name becomes one "concept" token that is run through the text
stream of the frozen PixelDiT next to the image (see PixDiT_T2I.forward). The
similarity between image tokens and concept tokens in the attention output
space gives a per-patch score for every class; a mask proposal is classified
by averaging those scores over the mask.
"""
import logging
import math
import re
from typing import Dict, List, Tuple

import torch
from torch import nn
from torch.nn import functional as F

logger = logging.getLogger(__name__)


# Dataset class names that are glued words or abbreviations. Values may hold
# comma-separated synonyms (split by SPLIT_SYNONYMS like any other name).
NAME_FIXES = {
    "aeroplane": "aeroplane, airplane",
    "diningtable": "dining table",
    "pottedplant": "potted plant",
    "motorbike": "motorbike, motorcycle",
    "tvmonitor": "tv monitor, television",
    "tv": "tv, television",
    "playingfield": "playing field",
    "waterdrops": "water drops",
}
# COCO-Stuff qualifiers that are not part of the object's name.
_NAME_SUFFIXES = ("-merged", "-other", "-stuff")


def clean_class_name(name: str) -> str:
    """Normalise one dataset class name (may return comma-separated synonyms)."""
    name = name.strip()
    key = name.lower()
    if key in NAME_FIXES:
        return NAME_FIXES[key]
    changed = True
    while changed:
        changed = False
        for sfx in _NAME_SUFFIXES:
            if key.endswith(sfx):
                key = key[: -len(sfx)]
                name = name[: -len(sfx)]
                changed = True
    if key in NAME_FIXES:
        return NAME_FIXES[key]
    return re.sub(r"\s+", " ", name.replace("_", " ").replace("-", " ")).strip()


def class_name_variants(name: str, clean: bool = True, split: bool = True) -> List[str]:
    """The concept strings of one class: cleaned and split into synonyms,
    duplicates removed, order kept (the first is the main name)."""
    full = clean_class_name(name) if clean else name.strip()
    parts = [p.strip() for p in full.split(",")] if split else [full]
    out = []
    for p in parts:
        if p and p.lower() not in {o.lower() for o in out}:
            out.append(p)
    return out or [name.strip()]


def instruction_prefix(default_prompt: str) -> str:
    """The instruction part of the default prompt, ending with 'User Prompt: '."""
    idx = default_prompt.rfind("User Prompt:")
    if idx < 0:
        raise ValueError("default_prompt has no 'User Prompt:' to cut the instruction at.")
    return default_prompt[:idx] + "User Prompt: "


def _encode_in_template(tokenizer, text_encoder, name, template, pool, device):
    """Pooled hidden states of `name`'s own tokens inside `template` -> ((D,), start
    token index of the name, whether the name's tokens were located)."""
    prefix, suffix = template.split("{target}")
    # Tokens before the name (special tokens included). rstrip: SentencePiece
    # attaches the space before the name to the name's first token.
    prefix_ids = tokenizer(prefix.rstrip()).input_ids
    start = len(prefix_ids)
    n_suffix = len(tokenizer(suffix, add_special_tokens=False).input_ids) if suffix.strip() else 0
    tokens = tokenizer(template.format(target=name), return_tensors="pt").to(device)
    ids = tokens.input_ids[0].tolist()
    n = len(ids)
    s, e = start, n - n_suffix
    found = ids[:start] == prefix_ids and s < e
    if not found:
        # The tokenizer merged the name with the template; fall back to every
        # token after the leading special tokens.
        s, e = min(len(tokenizer("").input_ids), n - 1), n
    hidden = text_encoder(tokens.input_ids, tokens.attention_mask)[0][0]  # (n, D)
    hidden = hidden[s:e].float()
    return (hidden.mean(0) if pool == "mean" else hidden[-1]), start, found


@torch.no_grad()
def encode_concepts(
    tokenizer,
    text_encoder,
    names: List[str],
    template="A picture of a {target}",
    pool: str = "mean",
    device: str = "cuda",
    context: str = "",
    clean_names: bool = False,
    split_synonyms: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Text-encoder vectors for the concepts of every class.

    Each class name is turned into one or more variants (cleaned / split into
    synonyms, see class_name_variants); each variant is encoded inside every
    template (a str or a list of str, each with one '{target}', prefixed by
    `context`) and the hidden states of the variant's own tokens are pooled
    ("mean", or "last" = its final token; the encoder is causal, so the last
    token has seen the whole name), then averaged over the templates.

    Returns (N, D) float32 embeddings (N >= K variants), the (N,) class index of
    every variant, and the token index at which the name starts in the first
    template, used as the text position of every concept.
    """
    if pool not in ("mean", "last"):
        raise ValueError(f"MODEL.CONCEPT.POOL must be 'mean' or 'last', got {pool!r}")
    templates = [template] if isinstance(template, str) else list(template)
    if not templates:
        raise ValueError("MODEL.CONCEPT.TEMPLATE(S): no template given.")
    for t in templates:
        if t.count("{target}") != 1:
            raise ValueError(f"Concept templates need exactly one '{{target}}', got {t!r}")
    templates = [context + t for t in templates]

    embs, classes = [], []
    start = None
    warned = set()
    for k, name in enumerate(names):
        for variant in class_name_variants(name, clean=clean_names, split=split_synonyms):
            acc = []
            for t in templates:
                e, s, found = _encode_in_template(tokenizer, text_encoder, variant, t, pool, device)
                if start is None:
                    start = s
                if not found and t not in warned:
                    logger.warning(
                        "Could not locate the tokens of %r in %r; pooling over the whole "
                        "prompt for such names.", variant, t,
                    )
                    warned.add(t)
                acc.append(e)
            embs.append(torch.stack(acc).mean(0))
            classes.append(k)
    return torch.stack(embs, dim=0), torch.tensor(classes, dtype=torch.long), start


@torch.no_grad()
def encode_concepts_sentence(
    encode_fn,
    names: List[str],
    template="A picture of a {target}",
    clean_names: bool = False,
    split_synonyms: bool = False,
    batch_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sentence-level text vectors for the concepts of every class, for a
    contrastive text encoder such as CLIP (MASK_HEAD.TEXT_ENCODER "clip").

    Same variants as encode_concepts (cleaned / split into synonyms), but every
    variant is encoded as a whole prompt: encode_fn(List[str]) -> (B, D), e.g.
    CLIP's encode_text (the EOT token after the text projection, unnormalised,
    as Talk2DINO feeds it to its projection). The prompts of a variant are
    averaged over the templates.

    Returns (N, D) float32 embeddings (N >= K variants) and the (N,) class index
    of every variant."""
    templates = [template] if isinstance(template, str) else list(template)
    if not templates:
        raise ValueError("MODEL.CONCEPT.TEMPLATE(S): no template given.")
    for t in templates:
        if t.count("{target}") != 1:
            raise ValueError(f"Concept templates need exactly one '{{target}}', got {t!r}")
    variants, classes = [], []
    for k, name in enumerate(names):
        for variant in class_name_variants(name, clean=clean_names, split=split_synonyms):
            variants.append(variant)
            classes.append(k)
    prompts = [t.format(target=v) for v in variants for t in templates]
    out = []
    for i in range(0, len(prompts), batch_size):
        out.append(encode_fn(prompts[i:i + batch_size]).float().cpu())
    embs = torch.cat(out).view(len(variants), len(templates), -1).mean(1)
    return embs, torch.tensor(classes, dtype=torch.long)


def in_batch_infonce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE with in-batch negatives (Talk2DINO's loss, CLIP-style),
    for masks against class prompts.

    logits:  (M, K) scaled similarities of the batch's M matched masks with every
             class of the training vocabulary (synonyms already reduced).
    targets: (M,) class of every mask.
    Only the P classes present in the batch take part (the batch's prompts):
      mask -> text: cross-entropy of each mask over the P prompts;
      text -> mask: for each prompt, a softmax over the M masks; the masks of that
                    class are all positives (averaged), so several masks of one
                    class are not each other's negatives.
    Returns the mean of the two directions."""
    present, t = torch.unique(targets, return_inverse=True)       # (P,), (M,) in [0, P)
    sim = logits[:, present]                                       # (M, P)
    loss_m2t = F.cross_entropy(sim, t)
    pos = F.one_hot(t, present.numel()).to(sim.dtype)              # (M, P)
    logp = sim.log_softmax(dim=0)                                  # over the masks, per prompt
    loss_t2m = (-(logp * pos).sum(0) / pos.sum(0)).mean()
    return 0.5 * (loss_m2t + loss_t2m)


def caption_mil_scores(txt: torch.Tensor, regions: torch.Tensor, valid: torch.Tensor,
                       pool: str = "max", tau: float = 0.1) -> torch.Tensor:
    """Caption-to-image similarities for weakly supervised (caption) training.

    Talk2DINO grounds a caption by scoring it against one embedding per CLS
    attention head and keeping the best head. Here the candidate regions of an
    image are its class-agnostic masks (+ optionally the whole image).

    txt:     (T, D) unit-norm caption embeddings.
    regions: (B, M, D) unit-norm candidate-region embeddings of B images.
    valid:   (B, M) bool, the candidates that take part (every image needs >= 1).
    pool:    "max": best candidate (Talk2DINO's head selection);
             "lse": tau * log(mean(exp(s / tau))) over the valid candidates, a
                    soft maximum that tends to the max as tau -> 0 and to the
                    mean as tau -> inf.
    Returns (T, B) cosine-scale similarities."""
    if not bool(valid.any(-1).all()):
        raise ValueError("caption_mil_scores: every image needs at least one valid candidate region.")
    s = torch.einsum("td,bmd->tbm", txt.float(), regions.float())
    s = s.masked_fill(~valid[None], float("-inf"))
    if pool == "max":
        return s.amax(-1)
    if pool == "lse":
        if tau <= 0:
            raise ValueError(f"caption_mil_scores: tau must be > 0, got {tau}")
        n = valid.sum(-1).to(s.dtype)                                    # (B,)
        return tau * (torch.logsumexp(s / tau, dim=-1) - n.log()[None])
    raise ValueError(f"caption_mil_scores: pool must be 'max' or 'lse', got {pool!r}")


def symmetric_infonce(logits: torch.Tensor) -> torch.Tensor:
    """CLIP / Talk2DINO contrastive loss on a (B, B) caption x image logit matrix
    whose diagonal holds the matching pairs: mean of caption->image and
    image->caption cross-entropies."""
    t = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, t) + F.cross_entropy(logits.t(), t))


def text_standardization(concepts: torch.Tensor, rel_floor: float = 0.01) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-dimension mean and std of (N, D) text vectors, for MaskEmbedHead's
    frozen text space. The std is floored at rel_floor * its median, so that
    dimensions that barely vary over the vocabulary are not blown up to unit
    scale (they would then dominate the cosine with noise)."""
    c = concepts.detach().float()
    if c.shape[0] < 2:
        raise ValueError("text_standardization needs at least 2 text vectors.")
    mean = c.mean(0)
    std = c.std(0, unbiased=False)
    return mean, std.clamp(min=rel_floor * std.median().clamp(min=1e-12).item())


def load_vocabulary(path: str) -> List[str]:
    """Class names from a text file: one name per line (comma-separated
    synonyms allowed, as in the dataset labels); blank lines and lines starting
    with '#' are skipped, duplicates dropped (first occurrence kept)."""
    names = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                names.append(line)
    return list(dict.fromkeys(names))


def reduce_synonyms(
    scores: torch.Tensor, variant_class: torch.Tensor, num_classes: int, mode: str = "max"
) -> torch.Tensor:
    """Combine the per-variant scores (..., N) of a class's synonyms into one
    score per class (..., K). Identity when every class has a single variant."""
    if variant_class.numel() == num_classes:
        return scores
    if mode not in ("max", "mean", "first"):
        raise ValueError(f"MODEL.CONCEPT.SYNONYM_REDUCE must be 'max', 'mean' or 'first', got {mode!r}")
    if mode == "first":  # the main name of every class (see class_name_variants)
        vc = variant_class.to(scores.device)
        first = (vc[None] == torch.arange(num_classes, device=vc.device)[:, None]).int().argmax(1)
        return scores[..., first]
    idx = variant_class.to(scores.device).expand(*scores.shape[:-1], -1)
    out = scores.new_zeros(*scores.shape[:-1], num_classes)
    return out.scatter_reduce(
        -1, idx, scores, reduce="amax" if mode == "max" else "mean", include_self=False
    )


class ConceptLoRA(nn.Module):
    """Trainable low-rank update of the PixelDiT text-stream attention weights
    (qkv_y and proj_y of every block), applied to the concept tokens only.

    Attention is one-way (concepts read the image, nothing reads the concepts),
    so the image stream and the prompt stream are untouched. No parameter is
    tied to a class: a class enters only through its text embedding, so the
    adapter applies unchanged to class names never seen in training. The up
    projections start at zero, i.e. training starts from the frozen model.
    """

    def __init__(self, dim: int, num_blocks: int, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        if rank < 1:
            raise ValueError(f"MODEL.CONCEPT.LORA.RANK must be >= 1, got {rank}")
        self.scale = alpha / rank
        self.qkv_down = nn.ModuleList(nn.Linear(dim, rank, bias=False) for _ in range(num_blocks))
        self.qkv_up = nn.ModuleList(nn.Linear(rank, 3 * dim, bias=False) for _ in range(num_blocks))
        self.proj_down = nn.ModuleList(nn.Linear(dim, rank, bias=False) for _ in range(num_blocks))
        self.proj_up = nn.ModuleList(nn.Linear(rank, dim, bias=False) for _ in range(num_blocks))
        for up in list(self.qkv_up) + list(self.proj_up):
            nn.init.zeros_(up.weight)

    def _delta(self, down: nn.Linear, up: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        # In the adapter's own dtype (fp32), whatever dtype the frozen backbone runs in.
        with torch.autocast(x.device.type, enabled=False):
            d = up(down(x.to(down.weight.dtype))) * self.scale
        return d.to(x.dtype)

    def qkv(self, block_id: int, x: torch.Tensor) -> torch.Tensor:
        """Added to qkv_y(x) of block `block_id` (0-based): (..., dim) -> (..., 3 * dim)."""
        return self._delta(self.qkv_down[block_id], self.qkv_up[block_id], x)

    def proj(self, block_id: int, x: torch.Tensor) -> torch.Tensor:
        """Added to proj_y(x) of block `block_id` (0-based): (..., dim) -> (..., dim)."""
        return self._delta(self.proj_down[block_id], self.proj_up[block_id], x)


class ConceptMaskClassifier(nn.Module):
    """Per-patch concept scores -> class probabilities for every mask proposal.

    temperature:   divides the raw similarities before the softmax over classes.
    pixel_softmax: True  - softmax over the classes at every patch and layer,
                           averaged over layers, then averaged over the mask
                           (the saliency maps of the paper);
                   False - raw similarities averaged over layers and over the
                           mask, then one softmax per mask.
    binarize_masks: pool over the thresholded mask instead of its sigmoid.
    learned:       trained head (used with ConceptLoRA). The layers are combined
                   with learned weights, the similarities are multiplied by a
                   learned scale instead of divided by `temperature`, and the
                   softmax is taken once per mask (pixel_softmax is ignored).
    """

    def __init__(
        self,
        temperature: float = 1.0,
        pixel_softmax: bool = True,
        binarize_masks: bool = False,
        mask_threshold: float = 0.5,
        learned: bool = False,
        num_layers: int = 1,
        init_logit_scale: float = 20.0,
    ):
        super().__init__()
        self.learned = learned
        if learned:
            pixel_softmax = False
            self.layer_logits = nn.Parameter(torch.zeros(num_layers))
            self.logit_scale = nn.Parameter(torch.tensor(math.log(init_logit_scale)))
        if temperature <= 0:
            raise ValueError(f"MODEL.CONCEPT.TEMPERATURE must be positive, got {temperature}")
        self.temperature = temperature
        self.pixel_softmax = pixel_softmax
        self.binarize_masks = binarize_masks
        self.mask_threshold = mask_threshold

    def pixel_scores(self, scores: Dict[int, torch.Tensor]) -> torch.Tensor:
        """{layer: (B, P, K)} -> (B, P, K): class probabilities per patch when
        pixel_softmax, otherwise scaled similarities (logits)."""
        if self.learned:
            layers = sorted(scores)
            assert len(layers) == self.layer_logits.numel(), (layers, self.layer_logits.numel())
            w = self.layer_logits.softmax(dim=0)
            s = sum(w[j] * scores[k].float() for j, k in enumerate(layers))
            return s * self.logit_scale.exp().clamp(max=100.0)
        maps = [s.float() / self.temperature for s in scores.values()]
        if self.pixel_softmax:
            maps = [m.softmax(dim=-1) for m in maps]
        return torch.stack(maps, dim=0).mean(0)

    def pixel_map(self, scores: Dict[int, torch.Tensor], hw: Tuple[int, int]) -> torch.Tensor:
        """Class probabilities per patch as an image: (B, K, h, w)."""
        s = self.pixel_scores(scores)
        if not self.pixel_softmax:
            s = s.softmax(dim=-1)
        return s.transpose(1, 2).reshape(s.shape[0], s.shape[-1], hw[0], hw[1])

    @torch.no_grad()
    def forward(
        self,
        scores: Dict[int, torch.Tensor],
        mask_logits: torch.Tensor,
        hw: Tuple[int, int],
    ) -> torch.Tensor:
        """scores: {layer: (B, h*w, K)}, mask_logits: (B, Q, hm, wm) -> (B, Q, K)
        class probabilities (rows sum to 1, or to 0 for an empty binarized mask)."""
        s = self.pixel_scores(scores)  # (B, P, K)
        B, P, K = s.shape
        assert P == hw[0] * hw[1], (P, hw)
        if tuple(mask_logits.shape[-2:]) != tuple(hw):
            # Mask grid differs from the PixelDiT patch grid: resample the scores.
            s = F.interpolate(
                s.transpose(1, 2).reshape(B, K, hw[0], hw[1]),
                size=mask_logits.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).flatten(2).transpose(1, 2)
        m = mask_logits.float().sigmoid().flatten(2)  # (B, Q, P)
        if self.binarize_masks:
            m = (m > self.mask_threshold).float()
        return self.pool(s, m)

    def pool(self, pixel_scores: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Average `pixel_scores` (..., P, K), as returned by pixel_scores(), with
        per-patch mask weights (..., Q, P) -> (..., Q, K) class probabilities."""
        pooled = self.pool_logits(pixel_scores, weights)
        if not self.pixel_softmax:
            pooled = pooled.softmax(dim=-1) * (weights.sum(-1, keepdim=True) > 0)
        return pooled

    def pool_logits(self, pixel_scores: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Weighted average of `pixel_scores` over each mask, before any softmax
        over the classes: the class logits of the masks when not pixel_softmax."""
        weights = weights.float()
        area = weights.sum(-1, keepdim=True)
        return torch.einsum("...qp,...pk->...qk", weights, pixel_scores.float()) / area.clamp(min=1e-6)


class MaskEmbedHead(nn.Module):
    """Trained open-vocabulary mask classifier on PixelDiT image features
    (ODISE-style "category label supervision").

    Every mask is an average of the image tokens it covers, taken from several
    PixelDiT blocks of the concept-scoring pass (pooled per block, LayerNorm,
    combined with learned block weights) and mapped by an MLP to an embedding.
    The class names are mapped to the same space from their frozen text-encoder
    vectors (the concept embeddings: cleaned names, synonyms, template ensemble)
    by a class-agnostic projection; logits = learned scale * cosine similarity.
    No parameter is tied to a class, so new class names need no retraining.

    Keeping the text side open-vocabulary. A projection trained on the ~170
    training class names only learns the directions those names span; names
    outside that span (most of ADE-150) can land anywhere. Two remedies:
      - text_proj "frozen": no trainable text side at all. The class names stay
        in the text encoder's own space, standardised with fixed per-dimension
        statistics of a reference vocabulary (centring removes the large common
        component of the hidden states, scaling tames their outlier dimensions);
        the image MLP maps the masks into that space (embed_dim = text_dim), as
        SAN maps its masks into frozen CLIP.
      - text_proj "linear" / "mlp" + text_anchor_loss: the projection stays
        trainable, but the cosine similarities between projected names are pulled
        towards those of the frozen (standardised) names, over the anchor
        vocabulary, so the projection cannot reshape the text space freely.

    text_proj "talk2dino": the text projection psi of Talk2DINO (Barsellotti et
    al., arXiv:2411.19331), psi(t) = W_b tanh(W_a t + b_a) + b_b, applied to the
    raw (unnormalised) CLIP sentence embedding, no normalisation in front. Meant
    for MASK_HEAD.TEXT_ENCODER "clip"; the anchor loss works with it as well.

    image_proj (the vision side, MASK_HEAD.IMAGE_PROJ):
      - "mlp": per-layer LayerNorm (learned affine) + image MLP into embed_dim.
      - "none": no trainable vision-side parameters, as in Talk2DINO: the
        PixelDiT tokens themselves are the embeddings (only L2-normalised for
        the cosine), so embed_dim = feat_dim and the text side maps into them.
      - "norm": as "none", but every patch token goes through a LayerNorm
        without learned parameters *before* it is pooled over a mask, as
        Talk2DINO pools DINOv2's x_norm_patchtokens (normalised per patch).
        Pooling first would let a few high-norm patches of the un-normalised
        PixelDiT residual stream dominate a mask's mean. Region tokens (single
        tokens) are normalised as they are.
      - "l2": as "norm", with a per-patch L2 normalisation instead. For the
        REPA-projected tokens (MASK_HEAD.FEATURE_SPACE "repa"), which were
        trained with a cosine loss: only their direction carries information.
    """

    def __init__(
        self,
        feat_dim: int,
        text_dim: int,
        num_layers: int,
        embed_dim: int = 768,
        hidden_dim: int = 1024,
        text_proj: str = "linear",
        init_logit_scale: float = 20.0,
        dropout: float = 0.0,
        text_mean: torch.Tensor = None,
        text_std: torch.Tensor = None,
        anchor_concepts: torch.Tensor = None,
        image_proj: str = "mlp",
    ):
        """text_mean / text_std: (text_dim,) fixed standardisation of the text
        vectors (required for "frozen"; also the reference space of the anchor
        loss). anchor_concepts: (M, text_dim) text vectors the anchor loss runs
        on (None = no anchor loss). All three are non-persistent buffers: they are
        recomputed from the class names when the model is built, so checkpoints
        do not carry them and older checkpoints still load."""
        super().__init__()
        if text_proj not in ("linear", "mlp", "frozen", "talk2dino"):
            raise ValueError(
                "MODEL.CONCEPT.MASK_HEAD.TEXT_PROJ must be 'linear', 'mlp', 'frozen' or 'talk2dino', "
                f"got {text_proj!r}"
            )
        if text_proj == "frozen" and (text_mean is None or text_std is None):
            raise ValueError("MaskEmbedHead: text_proj 'frozen' needs text_mean and text_std.")
        if image_proj not in ("mlp", "none", "norm", "l2"):
            raise ValueError(
                f"MODEL.CONCEPT.MASK_HEAD.IMAGE_PROJ must be 'mlp', 'none', 'norm' or 'l2', got {image_proj!r}"
            )
        if text_proj == "frozen" and image_proj != "mlp":
            raise ValueError(
                "MASK_HEAD.TEXT_PROJ 'frozen' and IMAGE_PROJ 'none'/'norm'/'l2' leave no trainable map between "
                "the text and image spaces (and their sizes differ). Use IMAGE_PROJ 'mlp' or a trainable TEXT_PROJ."
            )
        self.image_proj = image_proj
        if text_proj == "frozen":
            embed_dim = text_dim  # the masks are embedded straight into the text space
        if image_proj != "mlp":
            embed_dim = feat_dim  # the text side maps straight into the PixelDiT token space
        self.layer_logits = nn.Parameter(torch.zeros(num_layers))
        self.layer_norms = None
        self.img_mlp = None
        if image_proj == "mlp":
            self.layer_norms = nn.ModuleList(nn.LayerNorm(feat_dim) for _ in range(num_layers))
            self.img_mlp = nn.Sequential(
                nn.Linear(feat_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, embed_dim),
            )
        self.num_layers = num_layers
        self.embed_dim = embed_dim
        self.text_proj = None
        if text_proj == "talk2dino":
            # Talk2DINO's ProjectionLayer (act tanh, hidden_layer True): the hidden
            # width is the target embedding size.
            self.text_proj = nn.Sequential(
                nn.Linear(text_dim, embed_dim), nn.Tanh(), nn.Linear(embed_dim, embed_dim)
            )
        elif text_proj != "frozen":
            # The text-encoder hidden states have a large, uneven scale: normalise first.
            text_layers = [nn.LayerNorm(text_dim)]
            if text_proj == "linear":
                text_layers.append(nn.Linear(text_dim, embed_dim))
            else:
                text_layers += [nn.Linear(text_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, embed_dim)]
            self.text_proj = nn.Sequential(*text_layers)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(init_logit_scale)))
        self.register_buffer(
            "text_mean",
            torch.zeros(text_dim) if text_mean is None else text_mean.detach().float().clone(),
            persistent=False,
        )
        self.register_buffer(
            "text_std",
            torch.ones(text_dim) if text_std is None else text_std.detach().float().clone(),
            persistent=False,
        )
        self.register_buffer(
            "anchor_concepts",
            torch.zeros(0, text_dim) if anchor_concepts is None else anchor_concepts.detach().float().clone(),
            persistent=False,
        )

    def patch_tokens(self, features: Dict[int, torch.Tensor]) -> Dict[int, torch.Tensor]:
        """{layer: (P, C)} image tokens -> the same, each patch layer-normalised
        (no learned parameters) with image_proj "norm", L2-normalised with "l2",
        unchanged otherwise."""
        return {k: self._normalize_tokens(v.float()) for k, v in features.items()}

    def _normalize_tokens(self, t: torch.Tensor) -> torch.Tensor:
        """The parameter-free per-token normalisation of image_proj."""
        if self.image_proj == "norm":
            return F.layer_norm(t, t.shape[-1:])
        if self.image_proj == "l2":
            return F.normalize(t, dim=-1)
        return t

    def pooled_tokens(self, features: Dict[int, torch.Tensor], weights: torch.Tensor) -> Dict[int, torch.Tensor]:
        """features: {layer: (P, C)} of one image, weights: (Q, P) mask weights on
        the patch grid -> {layer: (Q, C)} mask-weighted means of patch_tokens():
        what token_embeddings(..., prenormed=True) turns into mask embeddings."""
        layers = sorted(features)
        assert len(layers) == self.num_layers, (layers, self.num_layers)
        weights = weights.float()
        area = weights.sum(-1, keepdim=True).clamp(min=1e-6)
        feats = self.patch_tokens(features)
        return {k: (weights @ feats[k]) / area for k in layers}

    def mask_embeddings(self, features: Dict[int, torch.Tensor], weights: torch.Tensor) -> torch.Tensor:
        """features: {layer: (P, C)} of one image, weights: (Q, P) mask weights
        on the patch grid -> (Q, embed_dim) unit-norm mask embeddings."""
        return self.token_embeddings(self.pooled_tokens(features, weights), prenormed=True)

    def token_embeddings(self, tokens: Dict[int, torch.Tensor], prenormed: bool = False) -> torch.Tensor:
        """tokens: {layer: (Q, C)} one feature vector per mask and layer (pooled
        image tokens, or SAN-style region-token states) -> (Q, embed_dim)
        unit-norm mask embeddings. prenormed: the tokens come from
        pooled_tokens() / patch_tokens(), so image_proj "norm" / "l2" was already
        applied per patch (it is applied to the tokens themselves otherwise)."""
        layers = sorted(tokens)
        assert len(layers) == self.num_layers, (layers, self.num_layers)
        w = self.layer_logits.softmax(0)
        pooled = 0
        for j, k in enumerate(layers):
            t = tokens[k].float()
            if self.image_proj == "mlp":
                t = self.layer_norms[j](t)
            elif not prenormed:
                t = self._normalize_tokens(t)  # no learned scale / shift
            pooled = pooled + w[j] * t
        if self.img_mlp is not None:
            pooled = self.img_mlp(pooled)
        return F.normalize(pooled, dim=-1)

    def reference_text(self, concepts: torch.Tensor) -> torch.Tensor:
        """(N, text_dim) concept vectors -> (N, text_dim) unit-norm vectors in the
        frozen text space (fixed standardisation, nothing trained)."""
        return F.normalize((concepts.float() - self.text_mean) / self.text_std, dim=-1)

    def text_embeddings(self, concepts: torch.Tensor) -> torch.Tensor:
        """(N, text_dim) concept vectors -> (N, embed_dim) unit-norm embeddings."""
        if self.text_proj is None:
            return self.reference_text(concepts)
        return F.normalize(self.text_proj(concepts.float()), dim=-1)

    def text_anchor_loss(self, max_concepts: int = 1024):
        """Mean squared difference between the pairwise cosine similarities of
        the projected anchor names and those of the same names in the frozen
        text space (diagonal left out); at most max_concepts random names per
        call. None when there is nothing to anchor ("frozen", or no anchors)."""
        c = self.anchor_concepts
        if self.text_proj is None or c.shape[0] < 2:
            return None
        if c.shape[0] > max_concepts:
            c = c[torch.randperm(c.shape[0], device=c.device)[:max_concepts]]
        ref = self.reference_text(c)
        proj = self.text_embeddings(c)
        off = ~torch.eye(c.shape[0], dtype=torch.bool, device=c.device)
        return F.mse_loss((proj @ proj.t())[off], (ref @ ref.t())[off])

    def logits(self, features, weights, concepts, variant_class, num_classes, reduce="max", tokens=None,
               prenormed=False):
        """-> (Q, K) class logits of the masks (synonyms combined per class).
        tokens: {layer: (Q, C)} tokens to embed instead of pooling `features`
        with `weights` (both ignored then): region-token states, or the output of
        pooled_tokens() with prenormed=True."""
        if tokens is not None:
            img = self.token_embeddings(tokens, prenormed=prenormed)
        else:
            img = self.mask_embeddings(features, weights)
        return self.class_logits(img, concepts, variant_class, num_classes, reduce)

    def class_logits(self, img, concepts, variant_class, num_classes, reduce="max"):
        """(Q, embed_dim) unit-norm embeddings -> (Q, K) scaled class logits."""
        txt = self.text_embeddings(concepts)
        s = img @ txt.t()  # (Q, N)
        s = reduce_synonyms(s, variant_class, num_classes, reduce)
        return s * self.logit_scale.exp().clamp(max=100.0)

    def dense_logits(self, features, concepts, variant_class, num_classes, reduce="max", chunk=4096):
        """Talk2DINO's own inference, without masks: every patch token (embedded
        exactly as a one-patch mask would be) against the class names.
        features: {layer: (P, C)} of one image -> (P, K) class logits."""
        feats = self.patch_tokens(features)
        P = next(iter(feats.values())).shape[0]
        out = []
        for a in range(0, P, chunk):
            img = self.token_embeddings({k: v[a:a + chunk] for k, v in feats.items()}, prenormed=True)
            out.append(self.class_logits(img, concepts, variant_class, num_classes, reduce))
        return torch.cat(out)


def ensemble_probs(concept_probs: torch.Tensor, head_logits: torch.Tensor, alpha: float) -> torch.Tensor:
    """Geometric ensemble p ∝ p_concept^(1 - alpha) * p_head^alpha over the classes.
    Rows of concept_probs that are all zero (empty masks) stay zero."""
    if alpha <= 0:
        return concept_probs
    head = head_logits.float().log_softmax(-1)
    if alpha >= 1:
        out = head.exp()
    else:
        out = ((1 - alpha) * concept_probs.float().clamp(min=1e-8).log() + alpha * head).softmax(-1)
    return out * (concept_probs.sum(-1, keepdim=True) > 0)
