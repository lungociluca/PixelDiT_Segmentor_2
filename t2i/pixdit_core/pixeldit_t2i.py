import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from typing import Tuple

from .pixeldit_c2i import PatchTokenEmbedder, PixelTokenEmbedder, PiTBlock
from .modules import (
    FinalLayer,
    FeedForward,
    RMSNorm,
    TimestepConditioner,
    apply_adaln,
    apply_rotary_emb,
    freqs_cis_2d_at,
    precompute_freqs_cis_2d,
)

import t2i.config as local_config

class MMDiTJointAttention(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            block_id: int = -1

    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qkv_x = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.qkv_y = nn.Linear(dim, dim * 3, bias=qkv_bias)

        self.q_norm_x = RMSNorm(self.head_dim)
        self.k_norm_x = RMSNorm(self.head_dim)
        self.q_norm_y = RMSNorm(self.head_dim)
        self.k_norm_y = RMSNorm(self.head_dim)

        self.proj_x = nn.Linear(dim, dim)
        self.proj_y = nn.Linear(dim, dim)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop_x = nn.Dropout(proj_drop)
        self.proj_drop_y = nn.Dropout(proj_drop)
        self.block_id = block_id

    def forward(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            pos_img: torch.Tensor,
            pos_txt: torch.Tensor = None,
            attn_mask: torch.Tensor = None,
            concept: torch.Tensor = None,
            pos_concept: torch.Tensor = None,
            concept_adapter=None,
            image_adapter=None,
    ) -> Tuple[torch.Tensor, ...]:
        # image_adapter: optional trainable low-rank update of qkv_x / proj_x (same
        # interface as concept_adapter), applied to the image tokens. Unlike the
        # concept adapter it changes the image (and prompt) stream, so it is only
        # passed in the concept-scoring pass, never in the side adapter's pass.
        # concept_adapter: optional trainable low-rank update of qkv_y / proj_y that
        # is applied to the concept tokens only (see san.model.concept_classifier.
        # ConceptLoRA); the prompt tokens keep the frozen weights.
        # concept: optional (B, K, C) concept tokens (ConceptAttention,
        # arXiv:2502.04320). They go through the text-stream weights and attend to
        # the image tokens and to each other; image and prompt tokens never attend
        # to them, so out_x / out_y are exactly what they are without concepts.
        # With concepts the return value is (out_x, out_y, out_concept, raw_x,
        # raw_concept), raw_* being the attention outputs before the output
        # projections proj_x / proj_y: per head, a convex combination of the same
        # value vectors for image and concept queries, i.e. one shared space.
        B, Nx, C = x.shape
        By, Ny, Cy = y.shape
        assert B == By and C == Cy, "x and y must share batch and channel dims"

        qkv_x = self.qkv_x(x)
        if image_adapter is not None:
            qkv_x = qkv_x + image_adapter.qkv(self.block_id, x)
        qkv_x = qkv_x.reshape(B, Nx, 3, self.num_heads, C // self.num_heads).permute(2, 0, 1, 3, 4)
        qx, kx, vx = qkv_x[0], qkv_x[1], qkv_x[2]
        qx = self.q_norm_x(qx)
        kx = self.k_norm_x(kx)

        qkv_y = self.qkv_y(y).reshape(B, Ny, 3, self.num_heads, C // self.num_heads).permute(2, 0, 1, 3, 4)
        qy, ky, vy = qkv_y[0], qkv_y[1], qkv_y[2]
        qy = self.q_norm_y(qy)
        ky = self.k_norm_y(ky)

        qx, kx = apply_rotary_emb(qx, kx, freqs_cis=pos_img)
        if pos_txt is not None:
            qy, ky = apply_rotary_emb(qy, ky, freqs_cis=pos_txt)

        qx = qx.transpose(1, 2)
        kx = kx.transpose(1, 2)
        vx = vx.transpose(1, 2)

        qy = qy.transpose(1, 2)
        ky = ky.transpose(1, 2)
        vy = vy.transpose(1, 2)

        q_joint = torch.cat([qy, qx], dim=2)
        k_joint = torch.cat([ky, kx], dim=2)
        v_joint = torch.cat([vy, vx], dim=2)

        out_joint = F.scaled_dot_product_attention(q_joint, k_joint, v_joint, dropout_p=0.0, attn_mask=attn_mask)
        out_y = out_joint[:, :, :Ny, :]
        out_x = out_joint[:, :, Ny:, :]

        out_y = out_y.transpose(1, 2).reshape(B, Ny, C)
        out_x = out_x.transpose(1, 2).reshape(B, Nx, C)
        raw_x = out_x

        if image_adapter is not None:
            out_x = self.proj_drop_x(self.proj_x(out_x) + image_adapter.proj(self.block_id, out_x))
        else:
            out_x = self.proj_drop_x(self.proj_x(out_x))
        out_y = self.proj_drop_y(self.proj_y(out_y))

        if concept is None:
            return out_x, out_y

        Nc = concept.shape[1]
        qkv_c = self.qkv_y(concept)
        if concept_adapter is not None:
            qkv_c = qkv_c + concept_adapter.qkv(self.block_id, concept)
        qkv_c = qkv_c.reshape(B, Nc, 3, self.num_heads, C // self.num_heads).permute(2, 0, 1, 3, 4)
        qc, kc, vc = qkv_c[0], qkv_c[1], qkv_c[2]
        qc = self.q_norm_y(qc)
        kc = self.k_norm_y(kc)
        if pos_concept is not None:
            qc, kc = apply_rotary_emb(qc, kc, freqs_cis=pos_concept)
        qc = qc.transpose(1, 2)
        kc = kc.transpose(1, 2)
        vc = vc.transpose(1, 2)
        # Concept queries over [image keys, concept keys]: cross-attention to the
        # image plus self-attention among the concepts. No padding mask is needed,
        # neither group has padded tokens.
        out_c = F.scaled_dot_product_attention(
            qc, torch.cat([kx, kc], dim=2), torch.cat([vx, vc], dim=2), dropout_p=0.0
        )
        out_c = out_c.transpose(1, 2).reshape(B, Nc, C)
        raw_c = out_c
        proj_c = self.proj_y(out_c)
        if concept_adapter is not None:
            proj_c = proj_c + concept_adapter.proj(self.block_id, out_c)
        out_c = self.proj_drop_y(proj_c)
        return out_x, out_y, out_c, raw_x, raw_c

    def region_attention(self, r, x, y, pos_img, pos_txt=None, attn_mask=None, bias=None, pos_region=None,
                         return_raw=False):
        """SAN-style region tokens: attention output of the region tokens r
        (B, Q, C), already normalised/modulated like image tokens, through the
        image-stream weights (qkv_x, q/k_norm_x, proj_x). Every region token
        attends to the prompt tokens (with the image queries' prompt mask), to the
        image tokens (+ `bias` on those logits) and to itself, not to the other
        region tokens. x / y: this block's normalised image / prompt tokens; their
        keys and values are computed without gradients.

        pos_region: (Q, head_dim // 2) RoPE of the region tokens (e.g. at their mask
                    centroids, see PixDiT_T2I.region_rope), applied to their queries
                    and keys like the image tokens' RoPE; None = no rotation, which
                    behaves like a token at image position (0, 0).

        attn_mask: the joint bool mask of the image stream ((B, 1, 1, Ny + Nx),
                   True = attend) or None.
        bias:      (B or 1, H or 1, Q, Nx) additive attention bias on the image keys.
        return_raw: also return the output before proj_x: (out, raw).
        """
        B, Nx, C = x.shape
        Ny, Nr, H = y.shape[1], r.shape[1], self.num_heads
        hd = C // H
        with torch.no_grad():
            kv_x = self.qkv_x(x).reshape(B, Nx, 3, H, hd)
            kx, vx = self.k_norm_x(kv_x[:, :, 1]), kv_x[:, :, 2]
            kv_y = self.qkv_y(y).reshape(B, Ny, 3, H, hd)
            ky, vy = self.k_norm_y(kv_y[:, :, 1]), kv_y[:, :, 2]
            _, kx = apply_rotary_emb(kx, kx, freqs_cis=pos_img)
            if pos_txt is not None:
                _, ky = apply_rotary_emb(ky, ky, freqs_cis=pos_txt)
            kx, vx, ky, vy = (t.transpose(1, 2) for t in (kx, vx, ky, vy))  # (B, H, N, hd)

        qkv_r = self.qkv_x(r).reshape(B, Nr, 3, H, hd).permute(2, 0, 1, 3, 4)
        qr, kr, vr = self.q_norm_x(qkv_r[0]), self.k_norm_x(qkv_r[1]), qkv_r[2]
        if pos_region is not None:
            qr, kr = apply_rotary_emb(qr, kr, freqs_cis=pos_region)
        qr, kr, vr = (t.transpose(1, 2) for t in (qr, kr, vr))              # (B, H, Q, hd)

        # Additive mask over [prompt keys, image keys, region keys].
        neg = float("-inf")
        Hb = bias.shape[1] if bias is not None else 1
        if attn_mask is not None:
            allowed = attn_mask.reshape(attn_mask.shape[0], -1)[:, :Ny]     # (B, Ny) bool
            m_txt = torch.zeros(allowed.shape, device=x.device, dtype=torch.float32).masked_fill(~allowed, neg)
            m_txt = m_txt[:, None, None, :].expand(B, Hb, Nr, Ny)
        else:
            m_txt = torch.zeros(B, Hb, Nr, Ny, device=x.device, dtype=torch.float32)
        if bias is not None:
            m_img = bias.float().expand(B, Hb, Nr, Nx)
        else:
            m_img = torch.zeros(B, Hb, Nr, Nx, device=x.device, dtype=torch.float32)
        eye = torch.eye(Nr, device=x.device, dtype=torch.bool)
        m_self = torch.zeros(Nr, Nr, device=x.device, dtype=torch.float32).masked_fill(~eye, neg)
        m_self = m_self[None, None].expand(B, Hb, Nr, Nr)
        mask = torch.cat([m_txt, m_img, m_self], dim=-1).to(qr.dtype)

        k = torch.cat([ky, kx, kr], dim=2)
        v = torch.cat([vy, vx, vr], dim=2)
        out = F.scaled_dot_product_attention(qr, k.to(qr.dtype), v.to(qr.dtype), attn_mask=mask)
        out = out.transpose(1, 2).reshape(B, Nr, C)
        proj = self.proj_drop_x(self.proj_x(out))
        return (proj, out) if return_raw else proj

class MMDiTBlockT2I(nn.Module):
    def __init__(self, hidden_size, groups, mlp_ratio=4.0, adaLN_modulation_img=None, adaLN_modulation_txt=None, block_id=-1):
        super().__init__()
        self.hidden_size = hidden_size
        self.groups = groups
        self.head_dim = hidden_size // groups

        self.norm_x1 = RMSNorm(hidden_size, eps=1e-6)
        self.norm_y1 = RMSNorm(hidden_size, eps=1e-6)

        self.attn = MMDiTJointAttention(hidden_size, num_heads=groups, qkv_bias=False, block_id=block_id)

        self.norm_x2 = RMSNorm(hidden_size, eps=1e-6)
        self.norm_y2 = RMSNorm(hidden_size, eps=1e-6)

        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp_x = FeedForward(hidden_size, mlp_hidden_dim)
        self.mlp_y = FeedForward(hidden_size, mlp_hidden_dim)

        self.adaLN_modulation_img = adaLN_modulation_img if adaLN_modulation_img is not None else nn.Sequential(nn.Linear(hidden_size, 6 * hidden_size, bias=True))
        self.adaLN_modulation_txt = adaLN_modulation_txt if adaLN_modulation_txt is not None else nn.Sequential(nn.Linear(hidden_size, 6 * hidden_size, bias=True))

        self.block_id = block_id

    def forward(self, x, y, c, pos_img, pos_txt=None, attn_mask=None, concept=None, pos_concept=None,
                concept_adapter=None, image_adapter=None):
        # Without `concept`: returns (x, y), as before.
        # With `concept` (B, K, hidden): returns (x, y, concept, attn_x, attn_concept,
        # raw_x, raw_concept), where concept has been updated by the text-stream
        # layers and attn_x / attn_concept are this block's attention outputs for the
        # image and concept tokens after the output projections (the "attention
        # output space" ConceptAttention compares in); raw_x / raw_concept the same
        # before the projections.
        shift_msa_x, scale_msa_x, gate_msa_x, shift_mlp_x, scale_mlp_x, gate_mlp_x = self.adaLN_modulation_img(c).chunk(6, dim=-1)
        shift_msa_y, scale_msa_y, gate_msa_y, shift_mlp_y, scale_mlp_y, gate_mlp_y = self.adaLN_modulation_txt(c).chunk(6, dim=-1)

        x_norm = apply_adaln(self.norm_x1(x), shift_msa_x, scale_msa_x)
        y_norm = apply_adaln(self.norm_y1(y), shift_msa_y, scale_msa_y)
        attn_c = None
        if concept is None:
            attn_x, attn_y = self.attn(x_norm, y_norm, pos_img, pos_txt, attn_mask, image_adapter=image_adapter)
        else:
            c_norm = apply_adaln(self.norm_y1(concept), shift_msa_y, scale_msa_y)
            attn_x, attn_y, attn_c, raw_x, raw_c = self.attn(
                x_norm, y_norm, pos_img, pos_txt, attn_mask, concept=c_norm, pos_concept=pos_concept,
                concept_adapter=concept_adapter, image_adapter=image_adapter,
            )

        x = x + gate_msa_x * attn_x
        y = y + gate_msa_y * attn_y

        x = x + gate_mlp_x * self.mlp_x(apply_adaln(self.norm_x2(x), shift_mlp_x, scale_mlp_x))
        y = y + gate_mlp_y * self.mlp_y(apply_adaln(self.norm_y2(y), shift_mlp_y, scale_mlp_y))
        if concept is None:
            return x, y

        concept = concept + gate_msa_y * attn_c
        concept = concept + gate_mlp_y * self.mlp_y(apply_adaln(self.norm_y2(concept), shift_mlp_y, scale_mlp_y))
        return x, y, concept, attn_x, attn_c, raw_x, raw_c

    def region_forward(self, r, x, y, c, pos_img, pos_txt=None, attn_mask=None, bias=None, pos_region=None,
                       return_attn=None):
        """One block for SAN-style region tokens r (B, Q, C): the image-stream
        update (adaLN, attention, gated residual, MLP) with this block's frozen
        weights, where the attention is MMDiTJointAttention.region_attention.
        x / y: this block's *input* image / prompt tokens. The image and prompt
        streams are not changed (they never attend to the region tokens), so
        they can come from a cache of the main pass. Returns the new r, or with
        return_attn "pre_proj" / "post_proj" (r, the region tokens' attention
        output of this block before / after proj_x)."""
        if return_attn not in (None, "pre_proj", "post_proj"):
            raise ValueError(f"return_attn must be None, 'pre_proj' or 'post_proj', got {return_attn!r}")
        shift_msa_x, scale_msa_x, gate_msa_x, shift_mlp_x, scale_mlp_x, gate_mlp_x = self.adaLN_modulation_img(c).chunk(6, dim=-1)
        with torch.no_grad():
            shift_msa_y, scale_msa_y = self.adaLN_modulation_txt(c).chunk(6, dim=-1)[:2]
            x_norm = apply_adaln(self.norm_x1(x), shift_msa_x, scale_msa_x)
            y_norm = apply_adaln(self.norm_y1(y), shift_msa_y, scale_msa_y)
        r_norm = apply_adaln(self.norm_x1(r), shift_msa_x, scale_msa_x)
        attn_r, raw_r = self.attn.region_attention(
            r_norm, x_norm, y_norm, pos_img, pos_txt, attn_mask, bias, pos_region=pos_region, return_raw=True
        )
        r = r + gate_msa_x * attn_r
        r = r + gate_mlp_x * self.mlp_x(apply_adaln(self.norm_x2(r), shift_mlp_x, scale_mlp_x))
        if return_attn is None:
            return r
        return r, (raw_r if return_attn == "pre_proj" else attn_r)

class PixDiT_T2I(nn.Module):
    def __init__(
        self,
        in_channels=3,
        num_groups=16,
        hidden_size=1152,
        pixel_hidden_size=64,
        pixel_attn_hidden_size=None,
        pixel_num_groups=None,
        patch_depth=26,
        pixel_depth=2,
        num_text_blocks=4,
        patch_size=16,
        txt_embed_dim=4096,
        txt_max_length=1024,
        use_text_rope: bool = True,
        text_rope_theta: float = 10000.0,
        repa_encoder_index: int = -1,
        use_pixel_abs_pos: bool = True,
        pit_adaln_post_modulation: bool = False,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(in_channels)
        self.hidden_size = int(hidden_size)
        self.num_groups = int(num_groups)
        self.patch_depth = int(patch_depth)
        self.pixel_depth = int(pixel_depth)
        self.num_text_blocks = int(num_text_blocks)
        self.patch_size = int(patch_size)
        self.pixel_hidden_size = int(pixel_hidden_size)
        self.txt_embed_dim = int(txt_embed_dim)
        self.txt_max_length = int(txt_max_length)
        self.use_text_rope = bool(use_text_rope)
        self.text_rope_theta = float(text_rope_theta)
        self.repa_encoder_index = int(repa_encoder_index)
        self.use_pixel_abs_pos = bool(use_pixel_abs_pos)
        self.pit_adaln_post_modulation = bool(pit_adaln_post_modulation)
        if self.pixel_depth <= 0:
            raise ValueError("PixDiT_T2I expects pixel_depth > 0 to retain the pixel pathway")

        self.pixel_embedder = PixelTokenEmbedder(in_channels, self.pixel_hidden_size, use_pixel_abs_pos=self.use_pixel_abs_pos)
        self.s_embedder = PatchTokenEmbedder(in_channels * patch_size ** 2, hidden_size, bias=True)
        self.t_embedder = TimestepConditioner(hidden_size)
        self.y_embedder = PatchTokenEmbedder(self.txt_embed_dim, hidden_size, bias=True, norm_layer=RMSNorm)
        self.y_pos_embedding = nn.Parameter(torch.randn(1, self.txt_max_length, hidden_size))

        self._shared_cond_adaln = None
        self._shared_cond_adaln_img = None
        self._shared_cond_adaln_txt = None
        self.patch_blocks = nn.ModuleList([
            MMDiTBlockT2I(
                self.hidden_size,
                self.num_groups,
                adaLN_modulation_img=self._shared_cond_adaln_img,
                adaLN_modulation_txt=self._shared_cond_adaln_txt,
                block_id=i
            )
            for i in range(min(self.patch_depth, local_config.layer_count))
        ])
        self.text_refine_blocks = None
        self.pixel_attn_hidden_size = (
            int(pixel_attn_hidden_size) if pixel_attn_hidden_size is not None else self.hidden_size
        )
        self.pixel_num_groups = int(pixel_num_groups) if pixel_num_groups is not None else self.num_groups
        # self.pixel_blocks = nn.ModuleList(
        #     [
        #         PiTBlock(
        #             self.pixel_hidden_size,
        #             self.hidden_size,
        #             patch_size=self.patch_size,
        #             num_heads=self.num_groups,
        #             mlp_ratio=4.0,
        #             attn_hidden_size=self.pixel_attn_hidden_size,
        #             attn_num_heads=self.pixel_num_groups,
        #             rope_fn=precompute_freqs_cis_2d,
        #             adaln_post_modulation=self.pit_adaln_post_modulation,
        #         )
        #         for _ in range(self.pixel_depth)
        #     ]
        # )

        # self.final_layer = FinalLayer(self.pixel_hidden_size, self.out_channels)

        self.precompute_pos = dict()
        self.precompute_pos_txt = dict()
        self.last_repa_tokens = None

        self.initialize_weights()

    def fetch_pos(self, height, width, device):
        if (height, width) in self.precompute_pos:
            return self.precompute_pos[(height, width)].to(device)
        else:
            pos = precompute_freqs_cis_2d(self.hidden_size // self.num_groups, height, width).to(device)
            self.precompute_pos[(height, width)] = pos
            return pos

    def fetch_pos_text(self, length, device):
        if length in self.precompute_pos_txt:
            return self.precompute_pos_txt[length].to(device)
        head_dim = self.hidden_size // self.num_groups
        freqs = 1.0 / (self.text_rope_theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
        positions = torch.arange(0, length, device=device).float().unsqueeze(1)
        angles = positions * freqs.unsqueeze(0)
        freqs_cis = torch.polar(torch.ones_like(angles), angles)
        self.precompute_pos_txt[length] = freqs_cis
        return freqs_cis

    def embed_concepts(self, concepts, batch, Ltxt, ref, position=0):
        """Raw text-encoder concept vectors (K, txt_embed_dim) -> concept tokens.

        Same projection + norm as the prompt tokens. Every concept is placed at
        the same text position (learned positional embedding and text RoPE), so
        no concept is favoured by where it sits. Returns (B, K, hidden) tokens in
        `ref`'s dtype and the (K, head_dim / 2) RoPE factors (None without text RoPE).
        """
        if concepts.dim() != 2 or concepts.shape[-1] != self.txt_embed_dim:
            raise ValueError(
                f"concepts must be (K, {self.txt_embed_dim}), got {tuple(concepts.shape)}"
            )
        position = int(position)
        if not 0 <= position < Ltxt:
            raise ValueError(f"concept position {position} outside the text length {Ltxt}")
        with torch.autocast(ref.device.type, enabled=False):
            proj = self.y_embedder.proj
            c = F.linear(
                concepts.to(ref.device, dtype=torch.float32),
                proj.weight.float(),
                proj.bias.float() if proj.bias is not None else None,
            )
            c = self.y_embedder.norm(c)
        c = c.to(ref.dtype)[None] + self.y_pos_embedding[:, position:position + 1, :].to(ref.dtype)
        c = c.expand(batch, -1, -1)
        pos_c = None
        if self.use_text_rope:
            pos_c = self.fetch_pos_text(Ltxt, ref.device)[position:position + 1].expand(concepts.shape[0], -1)
        return c, pos_c

    def initialize_weights(self):
        w = self.s_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.s_embedder.proj.bias, 0)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        # nn.init.zeros_(self.final_layer.linear.weight)
        # nn.init.zeros_(self.final_layer.linear.bias)

    def forward(self, x, t, y, s=None, mask=None, segment_data=None):
        B, _, H, W = x.shape
        Hs = H // self.patch_size
        Ws = W // self.patch_size
        L = Hs * Ws

        pos = self.fetch_pos(Hs, Ws, x.device)
        x_patches = torch.nn.functional.unfold(x, kernel_size=self.patch_size, stride=self.patch_size).transpose(1, 2)

        t_emb = self.t_embedder(t.view(-1)).view(B, -1, self.hidden_size)

        if y.dim() != 3:
            raise ValueError("Text embedding y must be [B, L, D]")
        Ltxt = min(y.shape[1], self.txt_max_length)  # same as upstream: keep all 300 tokens
        y = y[:, :Ltxt, :]
        # Project the raw text-encoder states in fp32. Their magnitude is large
        # (hence the RMSNorm right after the projection) and a 2304-term dot product
        # of them overflows float16; after the norm the embedding is O(1) and can go
        # back to the model dtype.
        with torch.autocast(x.device.type, enabled=False):
            proj = self.y_embedder.proj
            y_emb = F.linear(
                y.to(x.device, dtype=torch.float32),
                proj.weight.float(),
                proj.bias.float() if proj.bias is not None else None,
            )
            y_emb = self.y_embedder.norm(y_emb)
        # One prompt shared by the batch (1, L, D) or one per image (B, L, D).
        if y_emb.shape[0] not in (1, B):
            raise ValueError(f"text embedding batch {y_emb.shape[0]} is neither 1 nor the image batch {B}")
        y_emb = y_emb.to(x.dtype).view(-1, Ltxt, self.hidden_size).expand((B, -1, -1))
        y_emb = y_emb + self.y_pos_embedding[:, :Ltxt, :].to(y_emb.dtype)

        condition = torch.nn.functional.silu(t_emb)
        num_blocks = min(self.patch_depth, local_config.layer_count, len(self.patch_blocks))
        num_blocks_all = num_blocks
        input_layers = []
        tap_layers = None
        concept_layers = None
        concept_depth = 0
        c_emb = pos_c = None
        if segment_data is not None and segment_data.get("concepts") is not None:
            # ConceptAttention: segment_data["concepts"] is (K, txt_embed_dim), one
            # raw text-encoder vector per concept. For every layer k in
            # segment_data["concept_layers"] (1-based block index) the similarity of
            # each image token to each concept in block k's attention output space
            # is returned in segment_data["concept_scores"][k] as (B, Hs*Ws, K) fp32.
            # Optional: segment_data["concept_adapter"] (trainable low-rank update of
            # the concept path) and segment_data["concept_cosine"] (cosine instead
            # of dot-product similarity).
            # Attention-output features instead of (or next to) scores: for every
            # block k in segment_data["concept_feature_layers"], the concepts'
            # attention outputs (B, K, hidden) are returned in
            # segment_data["concept_features"][k], and for every block k in
            # segment_data["image_attn_layers"] the image tokens' attention outputs
            # (B, Hs*Ws, hidden) in segment_data["image_attn_features"][k], both
            # before ("pre_proj", default) or after ("post_proj") the output
            # projections, per segment_data["attn_space"].
            concept_layers = sorted(set(int(k) for k in segment_data.get("concept_layers") or []))
            cfeat_layers = sorted(set(int(k) for k in segment_data.get("concept_feature_layers") or []))
            iattn_layers = sorted(set(int(k) for k in segment_data.get("image_attn_layers") or []))
            attn_space = segment_data.get("attn_space", "pre_proj")
            if attn_space not in ("pre_proj", "post_proj"):
                raise ValueError(f"attn_space must be 'pre_proj' or 'post_proj', got {attn_space!r}")
            run_layers = concept_layers + cfeat_layers + iattn_layers
            if not run_layers or not 1 <= min(run_layers) <= max(run_layers) <= num_blocks:
                raise ValueError(
                    f"concept_layers {concept_layers} / concept_feature_layers {cfeat_layers} / "
                    f"image_attn_layers {iattn_layers}: at least one, all in 1..{num_blocks} "
                    f"(local_config.layer_count={local_config.layer_count}, patch_depth={self.patch_depth})"
                )
            concept_depth = max(run_layers)
            c_emb, pos_c = self.embed_concepts(
                segment_data["concepts"], B, Ltxt, x, segment_data.get("concept_position", 0)
            )
            concept_scores = {}
            concept_features = {}
            image_attn_features = {}
            concept_adapter = segment_data.get("concept_adapter")
            concept_cosine = bool(segment_data.get("concept_cosine", False))
        # Optional low-rank update of the image stream (concept-scoring pass only).
        image_adapter = segment_data.get("image_adapter") if segment_data is not None else None
        # Recompute block activations in backward when gradients flow through the
        # image stream (otherwise every block's 4096-token activations are kept).
        ckpt = image_adapter is not None and torch.is_grad_enabled() and bool(
            segment_data.get("grad_checkpoint", True)
        )

        def run_block(i, *args, **kwargs):
            if ckpt:
                return torch.utils.checkpoint.checkpoint(
                    self.patch_blocks[i], *args, use_reentrant=False, **kwargs
                )
            return self.patch_blocks[i](*args, **kwargs)

        if segment_data is not None:
            # Feature hook for downstream heads: the patch-grid size, plus image tokens
            # (B, Hs*Ws, hidden) for every layer in segment_data["feature_layers"]
            # (0 = patch embedding, k = output of patch block k), returned as
            # segment_data["features"] = {k: tensor}. Without "feature_layers", the
            # outputs of all run blocks are stacked in segment_data["patch_features"]
            # as (B, layers, Hs*Ws, hidden), as before.
            segment_data["hw"] = (Hs, Ws)
            tap_layers = segment_data.get("feature_layers")
            if tap_layers is not None:
                tap_layers = sorted(set(int(k) for k in tap_layers))
                if tap_layers and not 0 <= tap_layers[0] <= tap_layers[-1] <= num_blocks:
                    raise ValueError(
                        f"feature_layers {tap_layers} must lie in 0..{num_blocks} "
                        f"(local_config.layer_count={local_config.layer_count}, patch_depth={self.patch_depth})"
                    )
                # Blocks deeper than the last tapped layer are not needed.
                num_blocks = tap_layers[-1] if tap_layers else 0
                if concept_layers is not None:
                    num_blocks = max(num_blocks, concept_depth)
                features = {}
            patch_features = []
            # Region tokens (SAN-style): segment_data["block_input_layers"] lists
            # 1-based blocks whose *inputs* (image tokens s, prompt tokens y) are
            # returned in segment_data["block_inputs"][j] = (s, y), with the shared
            # block arguments in segment_data["block_ctx"]; see region_forward.
            input_layers = sorted(set(int(k) for k in segment_data.get("block_input_layers") or []))
            if input_layers and not 1 <= input_layers[0] <= input_layers[-1] <= num_blocks_all:
                raise ValueError(
                    f"block_input_layers {input_layers} must lie in 1..{num_blocks_all} "
                    f"(local_config.layer_count={local_config.layer_count}, patch_depth={self.patch_depth})"
                )
            if input_layers:
                # Block j's input is the output of block j - 1.
                num_blocks = max(num_blocks, input_layers[-1] - 1)
                block_inputs = {}

        if s is None:
            s0 = self.s_embedder(x_patches)
            pos_txt = self.fetch_pos_text(Ltxt, x.device) if self.use_text_rope else None
            attn_mask_joint = None
            if mask is not None and isinstance(mask, torch.Tensor):
                m = mask
                while m.dim() > 2 and m.size(1) == 1:
                    m = m.squeeze(1)
                if m.dim() == 3 and m.size(1) == 1:
                    m = m.squeeze(1)
                if m.dim() == 2:
                    pad = (m == 0)
                    pad_img = torch.zeros((B, L), dtype=torch.bool, device=x.device)
                    attn_mask_joint = torch.cat([pad[:, :Ltxt], pad_img], dim=1).view(B, 1, 1, Ltxt + L)
            self.last_repa_tokens = None
            s = s0
            if tap_layers is not None and 0 in tap_layers:
                features[0] = s0

            if input_layers:
                segment_data["block_ctx"] = {
                    "c": condition, "pos": pos, "pos_txt": pos_txt, "attn_mask": attn_mask_joint,
                }
            for i in range(num_blocks):
                if (i + 1) in input_layers:
                    block_inputs[i + 1] = (s, y_emb)
                if c_emb is not None and i < concept_depth:
                    s, y_emb, c_emb, attn_x, attn_c, raw_x, raw_c = run_block(
                        i, s, y_emb, condition, pos, pos_txt, attn_mask_joint,
                        concept=c_emb, pos_concept=pos_c, concept_adapter=concept_adapter,
                        image_adapter=image_adapter,
                    )
                    if (i + 1) in concept_layers:
                        # fp32: a hidden_size-term dot product of unnormalised vectors.
                        with torch.autocast(x.device.type, enabled=False):
                            ox, oc = attn_x.float(), attn_c.float()
                            if concept_cosine:
                                ox = F.normalize(ox, dim=-1)
                                oc = F.normalize(oc, dim=-1)
                            concept_scores[i + 1] = torch.einsum("bld,bkd->blk", ox, oc)
                    pre = attn_space == "pre_proj"
                    if (i + 1) in cfeat_layers:
                        concept_features[i + 1] = raw_c if pre else attn_c
                    if (i + 1) in iattn_layers:
                        image_attn_features[i + 1] = raw_x if pre else attn_x
                else:
                    s, y_emb = run_block(
                        i, s, y_emb, condition, pos, pos_txt, attn_mask_joint, image_adapter=image_adapter
                    )
                if 0 < self.repa_encoder_index == (i + 1):
                    self.last_repa_tokens = s
                if tap_layers is not None:
                    if (i + 1) in tap_layers:
                        features[i + 1] = s
                elif segment_data is not None:
                    patch_features.append(s)

            # The input of the block right after the last one run (block_input_layers
            # deeper than every tap) is the current s.
            if (num_blocks + 1) in input_layers:
                block_inputs[num_blocks + 1] = (s, y_emb)

            if tap_layers is not None:
                segment_data["features"] = features
            elif segment_data is not None:
                segment_data["patch_features"] = torch.stack(patch_features, dim=1)
            if concept_layers is not None:
                segment_data["concept_scores"] = concept_scores
                if cfeat_layers:
                    segment_data["concept_features"] = concept_features
                if iattn_layers:
                    segment_data["image_attn_features"] = image_attn_features
            if input_layers:
                segment_data["block_inputs"] = block_inputs
        return x

    def region_forward(self, block, r, block_input, ctx, bias=None, pos_region=None, return_attn=None):
        """Region tokens r (B, Q, C) through 1-based patch block `block`, given
        that block's cached input (s, y) and the block_ctx of the same pass.
        return_attn "pre_proj" / "post_proj": also return their attention output
        (see MMDiTBlockT2I.region_forward)."""
        x, y = block_input
        return self.patch_blocks[block - 1].region_forward(
            r, x, y, ctx["c"], ctx["pos"], ctx["pos_txt"], ctx["attn_mask"], bias, pos_region=pos_region,
            return_attn=return_attn,
        )

    def region_rope(self, weights, hw):
        """RoPE (Q, head_dim // 2) of region tokens at the centroids of their mask
        weights (Q, Hs*Ws) on the patch grid, in the coordinates of fetch_pos (a
        one-hot mask on patch j gives exactly fetch_pos row j)."""
        Hs, Ws = hw
        dev = weights.device
        y_pos, x_pos = torch.meshgrid(
            torch.linspace(0, 16.0, Hs, device=dev), torch.linspace(0, 16.0, Ws, device=dev), indexing="ij"
        )
        w = weights.float()
        area = w.sum(-1).clamp(min=1e-6)
        cx = (w @ x_pos.reshape(-1)) / area
        cy = (w @ y_pos.reshape(-1)) / area
        return freqs_cis_2d_at(self.hidden_size // self.num_groups, cx, cy)
