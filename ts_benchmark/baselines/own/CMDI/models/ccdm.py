import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
import math
from functools import partial
import numpy as np
from timm.models.vision_transformer import PatchEmbed, Attention, Mlp

def modulate(x, shift, scale):
    """AdaLN modulation function"""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)





class AttnMLP(nn.Module):
    def __init__(
            self,
            in_dim,
            hidden_dim=None,
            out_dim=None,
            norm_layer=None,
            bias=True,
            drop=0.
    ):
        super(AttnMLP, self).__init__()
        out_dim = out_dim or in_dim
        hidden_dim = hidden_dim or in_dim

        self.fc1 = nn.Linear(in_dim, hidden_dim, bias)
        self.act = nn.GELU(approximate="tanh")
        self.drop1 = nn.Dropout(drop)
        self.norm = norm_layer(hidden_dim) if norm_layer is not None else nn.Identity()
        self.fc2 = nn.Linear(hidden_dim, out_dim, bias)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class MLPResidual(nn.Module):
    """
    Simple MLP residual network with one hidden state.
    """
    def __init__(self, in_dim, out_dim, dropout=0.1):
        super(MLPResidual, self).__init__()
        self.lin_emb = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
            nn.Dropout(dropout)
        )
        self.lin_res = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        x_emb = self.lin_emb(x)
        x_res = self.lin_res(x)
        x_out = self.norm(x_emb+x_res)
        return x_out



class DataEmbedding(nn.Module):
    def __init__(self, in_dim, out_dim, n_emb):
        super(DataEmbedding, self).__init__()
        self.feat_embedding = [MLPResidual(in_dim, out_dim)]
        if n_emb > 1:
            for i in range(n_emb-1):
                self.feat_embedding.append(MLPResidual(out_dim, out_dim))
        self.feat_embedding = nn.Sequential(*self.feat_embedding)

    def forward(self, x):
        return self.feat_embedding(x)

class PositionalEncoding1D(nn.Module):
    def __init__(self, d_model, max_len=4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)  # (max_len, d_model)
    def forward(self, L):
        return self.pe[:L]  # (L, d_model)


class StepEmbedding(nn.Module):
    def __init__(self, hidden_dim, freq_dim=256):
        super(StepEmbedding, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
        )
        self.freq_dim = freq_dim

    @staticmethod
    def sinusoidal_embedding(k, freq_dim, max_period=10000):
        half_dim = freq_dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half_dim, dtype=torch.float32) / half_dim
        ).to(device=k.device)
        k_freqs = k[:, None].float() * freqs[None]
        k_emb = torch.cat([torch.cos(k_freqs), torch.sin(k_freqs)], dim=-1)
        return k_emb  # (B, freq_dim)

    def forward(self, k):  # (B, )
        k_emb = self.sinusoidal_embedding(k, self.freq_dim)
        k_emb = self.mlp(k_emb)
        return k_emb  # (B, hidden_dim)


class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_dim, d_model, n_heads, attn_dropout, mlp_ratio=1.0, non_attn=False):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model({d_model}) must be divisible by n_heads({n_heads})"
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        if non_attn:
            self.attn = nn.Linear(d_model, d_model, bias=True)
        else:
            self.attn = Attention(dim=d_model,
                num_heads=n_heads,
                qkv_bias=True,
                attn_drop=attn_dropout,
                proj_drop=0.0,)
   
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(d_model*mlp_ratio)
        self.mlp = AttnMLP(in_dim=d_model, hidden_dim=mlp_hidden_dim, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 6*d_model, bias=True)
        )
        self.non_attn = non_attn

    def forward(self, x, c):
        """
        x: (B, num_feat, d_model), d_model=hidden_dim*2
        c: (B, hidden_dim)
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x_mod = modulate(self.norm1(x), shift_msa, scale_msa)
        x = x + gate_msa.unsqueeze(1) * self.attn(x_mod)#, x_mod, x_mod
        x_mod = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(x_mod)
        return x  # (B, num_feat, d_model)



class Decoder(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, hidden_dim, d_model, output_dim, n_emb):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
       #     DataEmbedding(d_model, d_model, n_emb-1),
            nn.Linear(d_model, output_dim)
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 2*d_model, bias=True)
        )

    def forward(self, x, k):
        """
        x: (B, num_feat, d_model)
        k: (B, hidden_dim)
        """
        shift, scale = self.adaLN_modulation(k).chunk(2, dim=1)
        x = modulate(self.norm(x), shift, scale)
        x = self.mlp(x)
        return x



class Downsample1D(nn.Module):
    """(B, L, C) -> (B, L/2, C) with stride-2 conv."""
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel_size,
                              stride=2, padding=pad, bias=True)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.conv.weight, nonlinearity='relu')
        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)

    def forward(self, x):               # x: (B,L,C)
        x = x.transpose(1, 2)           # (B,C,L)
        y = self.conv(x)                # (B,C,L/2)
        return y.transpose(1, 2)        # (B,L/2,C)
class Upsample1D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
    def forward(self, x, target_len=None):
        x = x.transpose(1,2)
        x = F.interpolate(x, size=target_len, mode="nearest")
        x = self.conv(x)
        return x.transpose(1,2)



def _apply_blocks(x, k_emb, blocks):
    for blk in blocks:
        x = blk(x, k_emb)
    return x



class CCDMNoiseNetwork(nn.Module):
    """
    CCDM-based noise prediction network for CMDI.
    Adapted from CCDM denoiser to work as a noise prediction network.
    """
    def __init__(self, feature_dim, context_dim, num_steps=1000, 
                 step_hidden_dim=128, n_heads=8, n_depth=4, 
                 mlp_ratio=1.0, attn_dropout=0.1, n_emb=2, non_attn=False, use_ushape: bool = True,depth_per_stage=(2,2,2)):
        super(CCDMNoiseNetwork, self).__init__()
        
        self.d_model = feature_dim
        self.context_dim = context_dim
        self.step_hidden_dim = step_hidden_dim
        self.use_ushape = use_ushape

        self.x_embedder = DataEmbedding(feature_dim, step_hidden_dim, n_emb)

        self.context_embedder = DataEmbedding(context_dim, step_hidden_dim, n_emb)
        self.mask_gain = nn.Parameter(torch.tensor(1.0))
        self.val_gain = nn.Parameter(torch.tensor(1.0))
        self.context_norm = nn.LayerNorm(2 * self.d_model, eps=1e-6)
 
        self.k_embedder = StepEmbedding(step_hidden_dim, freq_dim=256)
        
        # Transformer inner dim after concat[x, context]
        self.inner_dim = step_hidden_dim * 2
        # DiT transformer blocks

        self.blocks = nn.ModuleList([
            DiTBlock(step_hidden_dim, self.inner_dim, n_heads, attn_dropout, mlp_ratio, non_attn)
            for _ in range(n_depth)])
        # U-shape path (optional)

        if self.use_ushape:
            if depth_per_stage is None:
                # default: the same depth each stage
                depth_per_stage = (n_depth, n_depth, n_depth)
            assert len(depth_per_stage) == 3, "depth_per_stage must be a tuple/list of len 3"

            # Encoder
            self.enc1 = nn.ModuleList([
                DiTBlock(step_hidden_dim, self.inner_dim, n_heads, attn_dropout, mlp_ratio, non_attn)
                for _ in range(depth_per_stage[0])
            ])
            self.down1 = Downsample1D(self.inner_dim)

            self.enc2 = nn.ModuleList([
                DiTBlock(step_hidden_dim, self.inner_dim, n_heads, attn_dropout, mlp_ratio, non_attn)
                for _ in range(depth_per_stage[1])
            ])
            self.down2 = Downsample1D(self.inner_dim)

            # Bottleneck
            self.bottleneck = nn.ModuleList([
                DiTBlock(step_hidden_dim, self.inner_dim, n_heads, attn_dropout, mlp_ratio, non_attn)
                for _ in range(depth_per_stage[2])
            ])

            # Decoder
            self.up2 = Upsample1D(self.inner_dim)
            self.fuse2 = nn.Linear(self.inner_dim * 2, self.inner_dim)
            self.dec2 = nn.ModuleList([
                DiTBlock(step_hidden_dim, self.inner_dim, n_heads, attn_dropout, mlp_ratio, non_attn)
                for _ in range(depth_per_stage[1])
            ])

            self.up1 = Upsample1D(self.inner_dim)
            self.fuse1 = nn.Linear(self.inner_dim * 2, self.inner_dim)
            self.dec1 = nn.ModuleList([
                DiTBlock(step_hidden_dim, self.inner_dim, n_heads, attn_dropout, mlp_ratio, non_attn)
                for _ in range(depth_per_stage[0])
            ])

        self.decoder = Decoder(step_hidden_dim, self.inner_dim, feature_dim, n_emb)
        self.pos = PositionalEncoding1D(self.inner_dim)
        self.pos_scale_global = nn.Parameter(torch.tensor(0.2))

        # FiLM: k_emb ⊕ c_ctx → (gamma, beta)
        self.film_proj = nn.Linear(2 * self.step_hidden_dim, 2 * self.step_hidden_dim)
        self.film_act  = nn.Tanh()

        self.pos_scales = nn.Parameter(torch.tensor([0.2] * 5))

        self.initialize_weights()

    # -------- init helpers --------
    def initialize_weights(self):
        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        if self.use_ushape:
            for coll in [self.enc1, self.enc2, self.bottleneck, self.dec2, self.dec1]:
                for block in coll:
                    nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                    nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.decoder.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.decoder.adaLN_modulation[-1].bias, 0)

        # Init fuse layers if exist
        for name in ["fuse1", "fuse2"]:
            if hasattr(self, name):
                lin = getattr(self, name)
                nn.init.xavier_uniform_(lin.weight)
                nn.init.zeros_(lin.bias)


    def _add_pos(self, x, idx=None):
        pe = self.pos(x.size(1)).unsqueeze(0).to(x.dtype).to(x.device)
        scale = self.pos_scales[idx]
        return x + scale * pe

   # -------- forward --------
    def forward(self, x, t, context=None):
        """
        Args:
            x: (B, L, F) - noisy input
            t: (B,) - time steps
            context: (B, L, context_dim) - conditional information
        Returns:
            predicted_noise: (B, L, F)
        """
        B, L, F = x.shape
        assert context is not None, "context (B, L, context_dim) is required."
        context_emb = self.context_embedder(context)


        x_emb = self.x_embedder(x)                # (B, L, hd)
        k_emb = self.k_embedder(t)                # (B, hd)

        c_ctx = context_emb.mean(dim=1)         # (B, hd)
        k_emb = k_emb + c_ctx
        h = torch.cat([x_emb, context_emb], dim=-1)  # (B, L, inner_dim)

        if not self.use_ushape:
            # Plain path
            for block in self.blocks:
                h = self._add_pos(h)
                h = block(h, k_emb)               # (B, L, inner_dim)
            out = self.decoder(h, k_emb)          # (B, L, F)
            return out

        # U-shape path -----------------------------------------------------
        # Make length divisible by 4 (two downsamples)
        # Stage 1 @ L
        h  = self._add_pos(h,   idx=0)     # enc1
        h1 = _apply_blocks(h, k_emb, self.enc1)
        h2in = self.down1(h1)

        # Stage 2 @ L/2
        h2in = self._add_pos(h2in, idx=1)  # enc2
        h2 = _apply_blocks(h2in, k_emb, self.enc2)
        h3in = self.down2(h2)

        # Bottleneck @ L/4
        h3in = self._add_pos(h3in, idx=2)  # bottleneck
        h3 = _apply_blocks(h3in, k_emb, self.bottleneck)

        # Decoder @ L/2
        up2 = self.up2(h3, target_len=h2.size(1))
        h = torch.cat([up2, h2], dim=-1)
        h = self.fuse2(h)
        h = self._add_pos(h, idx=3)        # dec2
        h = _apply_blocks(h, k_emb, self.dec2)

        # Decoder @ L
        up1 = self.up1(h, target_len=h1.size(1))
        h = torch.cat([up1, h1], dim=-1)
        h = self.fuse1(h)
        h = self._add_pos(h, idx=4)        # dec1
        h = _apply_blocks(h, k_emb, self.dec1)


        # Output head
        out = self.decoder(h, k_emb)                # (B, L_pad, F)
        return out

