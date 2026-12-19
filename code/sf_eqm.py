"""
Drop-in PyTorch implementation of Semigroup Finite-Time Equilibrium Matching (SF-EqM)
for image U-Nets, DiTs, and Latent / RAE spaces.

Core components:
  1. Brachistochrone finite-time schedule: c*(gamma) = 2 * sqrt(1 - gamma), T* = 1.0
  2. Horizon embedding h in [0, 1] (NO noise-level / time conditioning gamma!)
  3. Unconditionally contractive Finite-Step Renormalization Semigroup training (JVP-free!)
  4. Zero-tuning K-step sampler (K in {1, 2, 4, 8, ...}) + Blind Partial Denoising + Adaptive Compute
"""
import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def c_brachistochrone(gamma: torch.Tensor, p: float = 0.5) -> torch.Tensor:
    """
    Normalized finite-time equilibrium schedule:
        c_p(gamma) = (1 / (1 - p)) * (1 - gamma)^p,   T* = 1.0.
    Default p = 0.5 is the unique minimax-optimal constant-deceleration schedule
    c*(gamma) = 2 * sqrt(1 - gamma) (Theorem 2b).
    """
    return (1.0 / (1.0 - p)) * torch.pow((1.0 - gamma).clamp(min=0.0), p)


class HorizonEmbedding(nn.Module):
    """
    Log-scaled sinusoidal embedding for the renormalization step horizon h in [0, 1].
    Note: h is the desired integration step size, NOT the noise level gamma.
    """
    def __init__(self, emb_dim: int = 128, max_freq: float = 128.0):
        super().__init__()
        freqs = torch.exp(torch.linspace(0.0, math.log(max_freq), emb_dim // 2))
        self.register_buffer("freqs", freqs)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h_feat = torch.log1p(16.0 * h) / math.log(17.0)
        args = h_feat[:, None] * self.freqs[None, :] * math.pi
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


class SelfAttention2d(nn.Module):
    """Lightweight multi-head self-attention at the U-Net bottleneck."""
    def __init__(self, channels: int, num_heads: int = 4, groups: int = 8):
        super().__init__()
        self.norm = nn.GroupNorm(groups, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.num_heads = num_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).view(B, 3, self.num_heads, C // self.num_heads, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        # (B, heads, HW, head_dim)
        q = q.transpose(-1, -2)
        k = k.transpose(-1, -2)
        v = v.transpose(-1, -2)
        attn = F.scaled_dot_product_attention(q, k, v)
        out = attn.transpose(-1, -2).reshape(B, C, H, W)
        return x + self.proj(out)


class ResBlock2d(nn.Module):
    """Residual 2D Conv block with optional AdaGN conditioning (for horizon h / class y)."""
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int = 0, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.cond_proj = nn.Linear(cond_dim, out_ch * 2) if cond_dim > 0 else None
        if self.cond_proj is not None:
            nn.init.zeros_(self.cond_proj.weight)
            nn.init.zeros_(self.cond_proj.bias)

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.norm2(h)
        if self.cond_proj is not None and cond is not None:
            scale, shift = self.cond_proj(cond).chunk(2, dim=-1)
            h = h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class StandardResUNet(nn.Module):
    """Autonomous baseline U-Net (no time/noise/horizon conditioning) matching SemigroupUNet capacity."""
    def __init__(self, in_channels: int = 1, hidden_dim: int = 64, use_attention: bool = True,
                 num_classes: Optional[int] = None, emb_dim: int = 128):
        super().__init__()
        cond_dim = emb_dim if num_classes is not None else 0
        self.y_emb = nn.Embedding(num_classes, emb_dim) if num_classes is not None else None

        self.in_conv = nn.Conv2d(in_channels, hidden_dim, 3, padding=1)
        self.enc1 = ResBlock2d(hidden_dim, hidden_dim, cond_dim)
        self.enc2 = ResBlock2d(hidden_dim, hidden_dim * 2, cond_dim)
        self.enc3 = ResBlock2d(hidden_dim * 2, hidden_dim * 4, cond_dim)

        self.bot1 = ResBlock2d(hidden_dim * 4, hidden_dim * 4, cond_dim)
        self.attn = SelfAttention2d(hidden_dim * 4) if use_attention else nn.Identity()
        self.bot2 = ResBlock2d(hidden_dim * 4, hidden_dim * 4, cond_dim)

        self.up3 = nn.ConvTranspose2d(hidden_dim * 4, hidden_dim * 2, kernel_size=2, stride=2)
        self.dec3 = ResBlock2d(hidden_dim * 4, hidden_dim * 2, cond_dim)
        self.up2 = nn.ConvTranspose2d(hidden_dim * 2, hidden_dim, kernel_size=2, stride=2)
        self.dec2 = ResBlock2d(hidden_dim * 2, hidden_dim, cond_dim)

        self.out_norm = nn.GroupNorm(8, hidden_dim)
        self.out_conv = nn.Conv2d(hidden_dim, in_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, y: Optional[torch.Tensor] = None) -> torch.Tensor:
        cond = self.y_emb(y) if (self.y_emb is not None and y is not None) else None
        e1 = self.enc1(self.in_conv(x), cond)
        e2 = self.enc2(F.avg_pool2d(e1, 2), cond)
        e3 = self.enc3(F.avg_pool2d(e2, 2), cond)

        b = self.bot2(self.attn(self.bot1(e3, cond)), cond)

        up3 = self.up3(b)
        if up3.shape[2:] != e2.shape[2:]:
            up3 = F.interpolate(up3, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([up3, e2], dim=1), cond)

        up2 = self.up2(d3)
        if up2.shape[2:] != e1.shape[2:]:
            up2 = F.interpolate(up2, size=e1.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([up2, e1], dim=1), cond)
        return self.out_conv(F.silu(self.out_norm(d2)))


class SemigroupUNet(nn.Module):
    """
    Autonomous Horizon-Renormalized U-Net F(x, h, y) for SF-EqM.
    Identical spatial backbone to StandardResUNet, adding only horizon embedding h in [0, 1].
    """
    def __init__(self, in_channels: int = 1, hidden_dim: int = 64, emb_dim: int = 128,
                 use_attention: bool = True, num_classes: Optional[int] = None):
        super().__init__()
        self.h_emb = HorizonEmbedding(emb_dim)
        self.y_emb = nn.Embedding(num_classes, emb_dim) if num_classes is not None else None

        self.in_conv = nn.Conv2d(in_channels, hidden_dim, 3, padding=1)
        self.enc1 = ResBlock2d(hidden_dim, hidden_dim, emb_dim)
        self.enc2 = ResBlock2d(hidden_dim, hidden_dim * 2, emb_dim)
        self.enc3 = ResBlock2d(hidden_dim * 2, hidden_dim * 4, emb_dim)

        self.bot1 = ResBlock2d(hidden_dim * 4, hidden_dim * 4, emb_dim)
        self.attn = SelfAttention2d(hidden_dim * 4) if use_attention else nn.Identity()
        self.bot2 = ResBlock2d(hidden_dim * 4, hidden_dim * 4, emb_dim)

        self.up3 = nn.ConvTranspose2d(hidden_dim * 4, hidden_dim * 2, kernel_size=2, stride=2)
        self.dec3 = ResBlock2d(hidden_dim * 4, hidden_dim * 2, emb_dim)
        self.up2 = nn.ConvTranspose2d(hidden_dim * 2, hidden_dim, kernel_size=2, stride=2)
        self.dec2 = ResBlock2d(hidden_dim * 2, hidden_dim, emb_dim)

        self.out_norm = nn.GroupNorm(8, hidden_dim)
        self.out_conv = nn.Conv2d(hidden_dim, in_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, h: torch.Tensor, y: Optional[torch.Tensor] = None) -> torch.Tensor:
        cond = self.h_emb(h)
        if self.y_emb is not None and y is not None:
            cond = cond + self.y_emb(y)

        e1 = self.enc1(self.in_conv(x), cond)
        e2 = self.enc2(F.avg_pool2d(e1, 2), cond)
        e3 = self.enc3(F.avg_pool2d(e2, 2), cond)

        b = self.bot2(self.attn(self.bot1(e3, cond)), cond)

        up3 = self.up3(b)
        if up3.shape[2:] != e2.shape[2:]:
            up3 = F.interpolate(up3, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([up3, e2], dim=1), cond)

        up2 = self.up2(d3)
        if up2.shape[2:] != e1.shape[2:]:
            up2 = F.interpolate(up2, size=e1.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([up2, e1], dim=1), cond)
        return self.out_conv(F.silu(self.out_norm(d2)))


class SFEqMLoss(nn.Module):
    """
    Unconditionally Contractive Finite-Step Renormalization Semigroup Loss (Theorem 4).
    JVP-free: compatible with FlashAttention, DiT, U-Net, and mixed precision.
    """
    def __init__(self, n_scales: int = 7, clean_anchor_weight: float = 0.02,
                 pure_noise_rg_frac: float = 0.15, p: float = 0.5):
        super().__init__()
        # Half-step dyadic grid: 2*h_half covers {2^-(n_scales-1), ..., 1.0}
        self.dyadic_half = [2.0 ** (-k) for k in range(n_scales, 0, -1)]
        self.clean_anchor_weight = clean_anchor_weight
        self.pure_noise_rg_frac = pure_noise_rg_frac
        self.p = p

    def forward(
        self,
        model: nn.Module,
        ema_model: nn.Module,
        x: torch.Tensor,
        progress: float = 1.0,
        y: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        B = x.shape[0]
        device = x.device
        view_shape = (B,) + (1,) * (x.ndim - 1)

        eps = torch.randn_like(x)
        gamma = torch.rand(B, device=device)
        g_view = gamma.view(view_shape)
        x_g = g_view * x + (1.0 - g_view) * eps
        c_g = c_brachistochrone(gamma, p=self.p).view(view_shape)
        v_eq = c_g * (eps - x)

        half = B // 2
        n_rg = B - half
        y_0 = y[:half] if y is not None else None
        y_rg = y[half:] if y is not None else None

        # 1. Boundary EqM anchor at h = 0
        pred_0 = model(x_g[:half], torch.zeros(half, device=device), y_0)
        loss_0 = F.mse_loss(pred_0, v_eq[:half])

        # 2. Finite-Step Renormalization Semigroup consistency: Phi_{2h} = Phi_h o Phi_h
        scales = torch.tensor(self.dyadic_half, device=device)
        max_lvl = min(len(scales), 1 + int(progress / 0.045))
        idx = torch.randint(0, max_lvl, (n_rg,), device=device)
        h_half = scales[idx]
        h_src = torch.where(idx == 0, torch.zeros_like(h_half), h_half)
        h_half_view = h_half.view((n_rg,) + (1,) * (x.ndim - 1))

        # Mix in exact pure-noise starting points (gamma = 0) to sharpen 1-2 NFE generation
        u_rg = x_g[half:].clone()
        n_pure = int(n_rg * self.pure_noise_rg_frac)
        if n_pure > 0:
            u_rg[:n_pure] = eps[half:half + n_pure]

        with torch.no_grad():
            f1 = ema_model(u_rg, h_src, y_rg)
            u_mid = u_rg - h_half_view * f1
            f2 = ema_model(u_mid, h_src, y_rg)
            target_rg = 0.5 * (f1 + f2)

        pred_rg = model(u_rg, 2.0 * h_half, y_rg)
        loss_rg = F.mse_loss(pred_rg, target_rg)

        # 3. Light equilibrium fixed-point anchor on clean data M: F(x, h) = 0
        n_clean = min(16, B)
        h_clean = 2.0 * scales[torch.randint(0, len(scales), (n_clean,), device=device)]
        y_clean = y[:n_clean] if y is not None else None
        loss_clean = (model(x[:n_clean], h_clean, y_clean) ** 2).mean()

        loss = loss_0 + loss_rg + self.clean_anchor_weight * loss_clean
        return loss, {
            "loss_0": loss_0.item(),
            "loss_rg": loss_rg.item(),
            "loss_clean": loss_clean.item(),
        }


class SFEqMSampler:
    """Zero-tuning semigroup sampler supporting 1-to-64 NFE, blind partial denoising, and adaptive compute."""
    def __init__(self, model: nn.Module):
        self.model = model

    @torch.no_grad()
    def sample(self, z_init: torch.Tensor, steps: int = 4, total_horizon: float = 1.0,
               y: Optional[torch.Tensor] = None, return_trajectory: bool = False):
        self.model.eval()
        x = z_init.clone()
        h_val = total_horizon / steps
        h = torch.full((x.shape[0],), h_val, device=x.device)
        traj = [x.cpu()] if return_trajectory else None
        for _ in range(steps):
            x = x - h_val * self.model(x, h, y)
            if return_trajectory:
                traj.append(x.cpu())
        return (x, traj) if return_trajectory else x

    @torch.no_grad()
    def sample_adaptive(self, z_init: torch.Tensor, step_h: float = 0.25,
                        threshold: float = 0.05, max_steps: int = 8,
                        y: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-sample adaptive compute: halts each trajectory independently once ||F(x, h)|| < threshold."""
        self.model.eval()
        x = z_init.clone()
        B = x.shape[0]
        h = torch.full((B,), step_h, device=x.device)
        active = torch.ones(B, dtype=torch.bool, device=x.device)
        steps_used = torch.zeros(B, dtype=torch.long, device=x.device)

        for _ in range(max_steps):
            if not active.any():
                break
            idx = active.nonzero(as_tuple=True)[0]
            y_sub = y[idx] if y is not None else None
            F_sub = self.model(x[idx], h[idx], y_sub)
            norms = F_sub.flatten(1).norm(dim=1) / math.sqrt(F_sub[0].numel())
            still_moving = norms >= threshold
            x[idx] = x[idx] - step_h * F_sub
            steps_used[idx] += 1
            active[idx] = still_moving

        return x, steps_used
