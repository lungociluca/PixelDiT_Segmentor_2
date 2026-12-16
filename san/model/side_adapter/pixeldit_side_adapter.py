"""Side adapter network for a frozen PixelDiT backbone.

Same side ViT, learnable queries and feature fusion as SAN's
RegionwiseSideAdapterNetwork. Each query predicts a mask and a class-agnostic
objectness score (object / no object). The attention-bias branch is optional
(enable_attn_bias): SAN-style per-head biases for the region tokens that the
mask head reads from PixelDiT (MODEL.CONCEPT.REGION_TOKENS.BIAS "learned").
"""
from functools import partial
from typing import Dict, List, Optional, Tuple

import torch
from detectron2.layers import ShapeSpec
from timm import create_model
from torch import nn

from ..layers import MLP, build_fusion_layer
from .side_adapter import SIDE_ADAPTER_REGISTRY, RegionwiseSideAdapterNetwork
from .timm_wrapper import PatchEmbed


class AttnBiasFactors:
    """The learned attention bias in factored form, bias[l, h, q] = <query
    embedding q, pixel embedding (l, h)>, kept in bfloat16.

    The full bias [B, layers, heads, N, h, w] is never built: the region tokens
    only need the queries the matcher assigned (training) or the kept masks
    (inference), so it is computed per image for those queries (bias()).
      query: [B, N, C]               query embeddings
      pixel: [B, layers, heads, C, h, w] per-pixel embeddings
    """

    dtype = torch.bfloat16

    def __init__(self, query: torch.Tensor, pixel: torch.Tensor):
        self.query = query.to(self.dtype)
        self.pixel = pixel.to(self.dtype)

    @property
    def shape(self):
        """Shape the full bias would have: (B, layers, heads, N, h, w)."""
        b, n, _ = self.query.shape
        _, l, hd, _, h, w = self.pixel.shape
        return (b, l, hd, n, h, w)

    def bias(self, i: int, query_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        """[layers, heads, S, h, w] bfloat16 bias of image i for the queries
        query_idx (S,) (None = all N)."""
        q = self.query[i] if query_idx is None else self.query[i, query_idx]   # (S, C)
        p = self.pixel[i]                                                      # (l, n, C, h, w)
        l, n, c, h, w = p.shape
        # Batched over (layer, head): p.reshape is a view, so nothing of the size of
        # the pixel embeddings is copied (an einsum would permute C to the end).
        # bf16 throughout: autocast would otherwise run the product in its own dtype.
        with torch.autocast(q.device.type, enabled=False):
            out = torch.matmul(q, p.reshape(l * n, c, h * w))                  # (l*n, S, h*w)
        return out.reshape(l, n, q.shape[0], h, w)

    def full(self) -> torch.Tensor:
        """The whole bias [B, layers, heads, N, h, w] (tests / inspection only)."""
        return torch.stack([self.bias(i) for i in range(self.query.shape[0])])


class MaskObjectnessDecoder(nn.Module):
    """Query/pixel MLPs -> mask logits, plus a linear class head on the queries."""

    def __init__(
        self,
        *,
        in_channels: int,
        num_classes: int = 1,
        embed_channels: int = 256,
        mlp_channels: int = 256,
        mlp_num_layers: int = 3,
    ):
        super().__init__()
        # Query branch (same as SAN's MLPMaskDecoder).
        self.query_mlp = MLP(in_channels, mlp_channels, embed_channels, mlp_num_layers)
        # Pixel branch: 1x1 convs on the dense side features.
        self.pix_mlp = MLP(
            in_channels,
            mlp_channels,
            embed_channels,
            mlp_num_layers,
            affine_func=partial(nn.Conv2d, kernel_size=1),
        )
        # num_classes + 1 logits, last one = no object (Mask2Former convention).
        self.class_embed = nn.Linear(in_channels, num_classes + 1)
        self.in_channels = in_channels
        self.embed_channels = embed_channels
        # Optional attention-bias branch (enable_attn_bias).
        self.attn_mlp = None
        self.bias_layers = self.bias_heads = 0
        self.detach_bias_inputs = False

    def enable_attn_bias(
        self, num_layers: int, num_heads: int, mlp_channels: int = 256, mlp_num_layers: int = 3,
        detach_inputs: bool = False,
    ):
        """SAN's attention-bias branch: a per-pixel MLP to num_layers x num_heads
        embeddings; bias[l, h, q] = <query embedding q, pixel embedding (l, h)>.
        The last layer starts at zero, so the bias starts at 0 everywhere.
        detach_inputs: the bias does not back-propagate into the side ViT / query
        MLP (only the branch itself is trained by it)."""
        self.bias_layers, self.bias_heads = int(num_layers), int(num_heads)
        self.detach_bias_inputs = bool(detach_inputs)
        self.attn_mlp = MLP(
            self.in_channels,
            mlp_channels,
            self.embed_channels * self.bias_layers * self.bias_heads,
            mlp_num_layers,
            affine_func=partial(nn.Conv2d, kernel_size=1),
        )
        last = self.attn_mlp.layers[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(
        self, query: torch.Tensor, x: torch.Tensor, with_bias: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[AttnBiasFactors]]:
        # query: [B,N,C]  x: [B,C,H,W]
        class_logits = self.class_embed(query)  # [B,N,K+1]
        query_embed = self.query_mlp(query)
        pix_embed = self.pix_mlp(x)
        # Mask logits in fp32: an unnormalised 256-term dot product, which is where
        # float16 autocast first overflows / loses resolution.
        with torch.autocast(query.device.type, enabled=False):
            mask_preds = torch.einsum(
                "bqc,bchw->bqhw", query_embed.float(), pix_embed.float()
            )  # [B,N,H,W]
        attn_bias = None
        if with_bias and self.attn_mlp is not None:
            q, xb = query_embed, x
            if self.detach_bias_inputs:
                q, xb = q.detach(), xb.detach()
            attn = self.attn_mlp(xb)  # [B, L*Hd*C, H, W]
            b, _, h, w = attn.shape
            attn = attn.reshape(b, self.bias_layers, self.bias_heads, self.embed_channels, h, w)
            # Factored, bf16: the bias is built per image for the queries in use.
            attn_bias = AttnBiasFactors(q, attn)
        return mask_preds, class_logits, attn_bias


@SIDE_ADAPTER_REGISTRY.register()
class PixelDiTSideAdapterNetwork(RegionwiseSideAdapterNetwork):
    """SAN side adapter that fuses PixelDiT patch features and decodes masks only.

    `input_shape` maps a PixelDiT layer index (0 = patch embedding, k = output of
    patch block k) to its ShapeSpec. MODEL.SIDE_ADAPTER.FUSION_MAP entries
    "k->j" add PixelDiT layer k to the side ViT tokens before side block j.

    forward(image, features) returns two lists, one entry per deep-supervision
    block during training (only the last one at inference):
      mask_preds:   [B, N, h, w] mask logits on the side ViT's patch grid
      class_logits: [B, N, K + 1] (K = 1 for class-agnostic training)
    and, after enable_attn_bias, a third value: the attention bias of the last
    output only, as AttnBiasFactors (bias(i, queries) -> [layers, heads, S, h, w]).
    """

    def enable_attn_bias(self, num_layers, num_heads, detach_inputs=False):
        sa_mlp = self.mask_decoder.query_mlp
        self.mask_decoder.enable_attn_bias(
            num_layers, num_heads,
            mlp_channels=sa_mlp.layers[0].out_features,
            mlp_num_layers=sa_mlp.num_layers,
            detach_inputs=detach_inputs,
        )

    @classmethod
    def from_config(cls, cfg, input_shape: Dict[int, ShapeSpec]):
        sa = cfg.MODEL.SIDE_ADAPTER
        vit = create_model(
            sa.VIT_NAME,
            sa.PRETRAINED,
            img_size=sa.IMAGE_SIZE,
            drop_path_rate=sa.DROP_PATH_RATE,
            fc_norm=False,
            num_classes=0,
            embed_layer=PatchEmbed,
        )
        # "src->tgt": backbone layer src is fused before side block tgt.
        x2side_map = {
            int(tgt): int(src) for src, tgt in [x.split("->") for x in sa.FUSION_MAP]
        }
        missing = sorted(set(x2side_map.values()) - set(input_shape))
        if missing:
            raise ValueError(
                f"SIDE_ADAPTER.FUSION_MAP uses PixelDiT layers {missing}, but only "
                f"{sorted(input_shape)} are extracted (MODEL.PIXELDIT.FEATURE_LAYERS)."
            )
        too_deep = sorted(t for t in x2side_map if t >= len(vit.blocks))
        if too_deep:
            raise ValueError(
                f"SIDE_ADAPTER.FUSION_MAP targets side blocks {too_deep}, but the "
                f"side ViT has {len(vit.blocks)} blocks (valid targets 0..{len(vit.blocks) - 1})."
            )
        bad_ds = [i for i in sa.DEEP_SUPERVISION_IDXS if not 1 <= i <= len(vit.blocks)]
        if bad_ds:
            raise ValueError(
                f"SIDE_ADAPTER.DEEP_SUPERVISION_IDXS {bad_ds} out of range 1..{len(vit.blocks)}."
            )
        fusion_layers = nn.ModuleDict(
            {
                f"layer_{tgt}": build_fusion_layer(
                    sa.FUSION_TYPE, input_shape[src].channels, vit.num_features
                )
                for tgt, src in x2side_map.items()
            }
        )
        num_classes = 1 if cfg.MODEL.SAN.CLASS_AGNOSTIC else cfg.MODEL.SAN.NUM_CLASSES
        return {
            "vit_model": vit,
            "num_queries": sa.NUM_QUERIES,
            "fusion_layers": fusion_layers,
            "fusion_map": x2side_map,
            "mask_decoder": MaskObjectnessDecoder(
                in_channels=vit.num_features,
                num_classes=num_classes,
                embed_channels=sa.ATTN_BIAS.EMBED_CHANNELS,
                mlp_channels=sa.ATTN_BIAS.MLP_CHANNELS,
                mlp_num_layers=sa.ATTN_BIAS.MLP_NUM_LAYERS,
            ),
            "deep_supervision_idxs": sa.DEEP_SUPERVISION_IDXS,
        }

    def decode_masks(self, features: List[Dict[str, torch.Tensor]]):
        if not self.training:
            features = [features[-1]]
        mask_preds, class_logits = [], []
        attn_bias = None
        with_bias = self.mask_decoder.attn_mlp is not None
        for k, feature in enumerate(features):
            # The bias is only used for the final output: computed there only.
            last = k == len(features) - 1
            mask_pred, class_logit, bias = self.mask_decoder(**feature, with_bias=with_bias and last)
            mask_preds.append(mask_pred)
            class_logits.append(class_logit)
            if bias is not None:
                attn_bias = bias
        if with_bias:
            return mask_preds, class_logits, attn_bias
        return mask_preds, class_logits
