"""
Final publication-grade benchmark for Semigroup Finite-Time Equilibrium Matching (SF-EqM).

Compares 8 methods across NFE in {1, 2, 4, 8, 16, 32, 64}:
  1. EqM-Linear        (Wang & Du, 2025): c(gamma) = 1 - gamma
  2. EqM-Truncated     (Wang & Du, 2025): c(gamma) = 4 * min(1, (1 - gamma) / 0.2)
  3. EqM-Smooth        (Minashkin, 2025): c(gamma) = 4 * r / sqrt(1 + r^2)
  4. FT-EqM            (Ablation: c*(gamma) = 2*sqrt(1-gamma) only, GD/NAG)
  5. SF-EqM-JVP        (Ablation: Differential Lie-Semigroup JVP -> tests Theorem 4 stiffness blow-up)
  6. RG-EqM-Linear     (Ablation: Finite-Step RG on Linear c(gamma)=1-gamma -> tests Theorem 2 finite-time necessity)
  7. SF-EqM (Ours)     (Finite-Time c*(gamma)=2*sqrt(1-gamma) + Unconditionally Contractive Finite-Step RG)
  8. OT-SF-EqM (Ours)  (SF-EqM + Minibatch Optimal Transport coupling)

Datasets:
  A. Embedded 8-Gaussians in R^32 (k=2, d=32, m=30)
  B. Embedded Swiss Roll  in R^32 (k=2, d=32, m=30)
  C. Embedded 8-Gaussians in R^64 (k=2, d=64, m=62) -- tests high-D scaling!
  D. Blind Partial Denoising from unknown gamma_0 in {0.0, 0.3, 0.5, 0.7, 0.9, 1.0}
"""
import copy
import json
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
np.random.seed(42)


# ==============================================================================
# 1. Datasets
# ==============================================================================

def make_orthogonal_basis(d_ambient: int, d_intrinsic: int, seed: int = 123) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(d_ambient, d_intrinsic, generator=g)
    Q, _ = torch.linalg.qr(A)
    return Q


class EmbeddedManifoldDataset:
    def __init__(self, shape: str, d_ambient: int = 32, seed: int = 123):
        self.shape = shape
        self.d_ambient = d_ambient
        self.d_intrinsic = 2
        self.name = f"{shape}_{d_ambient}d"
        self.Q = make_orthogonal_basis(d_ambient, 2, seed=seed)
        if shape == "8gaussians":
            angles = torch.linspace(0, 2 * math.pi, 9)[:-1]
            self.centers = 1.4 * torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
            self.mode_std = 0.12

    def sample_intrinsic(self, n: int, generator=None) -> torch.Tensor:
        if self.shape == "8gaussians":
            idx = torch.randint(0, 8, (n,), generator=generator)
            return self.centers[idx] + self.mode_std * torch.randn(n, 2, generator=generator)
        elif self.shape == "swissroll":
            t = 1.5 * math.pi + 3.0 * math.pi * torch.rand(n, generator=generator)
            z = torch.stack([t * torch.cos(t), t * torch.sin(t)], dim=-1) / 6.5
            return z + 0.03 * torch.randn(n, 2, generator=generator)
        else:
            raise ValueError(self.shape)

    def sample(self, n: int, generator=None) -> torch.Tensor:
        return self.sample_intrinsic(n, generator=generator) @ self.Q.T

    def decompose(self, x: torch.Tensor):
        z_par = x @ self.Q
        x_perp = x - z_par @ self.Q.T
        return z_par, x_perp


# ==============================================================================
# 2. Metrics
# ==============================================================================

@torch.no_grad()
def sinkhorn_w2(x: torch.Tensor, y: torch.Tensor, eps: float = 0.06, n_iters: int = 45) -> float:
    def _cost(a, b):
        C = torch.cdist(a, b, p=2.0) ** 2
        n, m = C.shape
        K_log = -C / eps
        u = torch.zeros(n)
        v = torch.zeros(m)
        log_a = -math.log(n)
        log_b = -math.log(m)
        for _ in range(n_iters):
            u = log_a - torch.logsumexp(K_log + v[None, :], dim=1)
            v = log_b - torch.logsumexp(K_log + u[:, None], dim=0)
        P = torch.exp(K_log + u[:, None] + v[None, :])
        return (P * C).sum().item()

    div = max(0.0, _cost(x, y) - 0.5 * (_cost(x, x) + _cost(y, y)))
    return math.sqrt(div)


@torch.no_grad()
def rbf_mmd2(x: torch.Tensor, y: torch.Tensor, sigmas=(0.25, 0.5, 1.0, 2.0, 4.0)) -> float:
    d_xx = torch.cdist(x, x) ** 2
    d_yy = torch.cdist(y, y) ** 2
    d_xy = torch.cdist(x, y) ** 2
    mmd = 0.0
    n = x.shape[0]
    for s in sigmas:
        g = 1.0 / (2.0 * s * s)
        k_xx = torch.exp(-g * d_xx)
        k_yy = torch.exp(-g * d_yy)
        k_xy = torch.exp(-g * d_xy)
        mmd += (k_xx.sum() - n) / (n * (n - 1)) + (k_yy.sum() - n) / (n * (n - 1)) - 2.0 * k_xy.mean()
    return max(0.0, (mmd / len(sigmas)).item())


@torch.no_grad()
def evaluate_samples(gen: torch.Tensor, real: torch.Tensor, dataset: EmbeddedManifoldDataset, fast: bool = False):
    z_gen, perp_gen = dataset.decompose(gen)
    z_real, _ = dataset.decompose(real)
    n_s = 300 if fast else 500
    w2_amb = sinkhorn_w2(gen[:n_s], real[:n_s], eps=0.08, n_iters=40)
    if fast:
        return {"W2_amb": w2_amb}
    w2_int = sinkhorn_w2(z_gen[:500], z_real[:500], eps=0.03, n_iters=50)
    mmd = rbf_mmd2(gen[:600], real[:600])
    off_man = perp_gen.norm(dim=-1).mean().item()
    var_ratio = (z_gen.var(dim=0).mean() / z_real.var(dim=0).mean()).item()
    return {
        "W2_amb": w2_amb,
        "W2_int": w2_int,
        "MMD2": mmd,
        "off_man": off_man,
        "var_ratio": var_ratio,
    }


# ==============================================================================
# 3. Minibatch OT Pairing
# ==============================================================================

@torch.no_grad()
def minibatch_ot_pair(x: torch.Tensor, eps_noise: torch.Tensor, reg: float = 0.05, n_iters: int = 20):
    B = x.shape[0]
    C = torch.cdist(x, eps_noise, p=2.0) ** 2
    K_log = -C / (reg * C.mean().clamp(min=1e-6))
    u = torch.zeros(B)
    v = torch.zeros(B)
    for _ in range(n_iters):
        u = -torch.logsumexp(K_log + v[None, :], dim=1)
        v = -torch.logsumexp(K_log + u[:, None], dim=0)
    P = torch.exp(K_log + u[:, None] + v[None, :])
    P = P / P.sum(dim=1, keepdim=True).clamp(min=1e-12)
    idx = torch.multinomial(P, num_samples=1).squeeze(-1)
    return x, eps_noise[idx]


# ==============================================================================
# 4. Models
# ==============================================================================

class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        freqs = torch.exp(torch.linspace(0, math.log(128.0), dim // 2))
        self.register_buffer("freqs", freqs)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # Embed log-scale + linear-scale smoothly so h in [0, 1] is well resolved from 1/64 to 1
        args = h[:, None] * self.freqs[None, :] * math.pi
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, hidden_dim: int, cond_dim: int = 0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.cond_proj = nn.Linear(cond_dim, hidden_dim * 2) if cond_dim > 0 else None
        if self.cond_proj is not None:
            nn.init.zeros_(self.cond_proj.weight)
            nn.init.zeros_(self.cond_proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor = None) -> torch.Tensor:
        h = self.norm1(x)
        if self.cond_proj is not None and cond is not None:
            scale, shift = self.cond_proj(cond).chunk(2, dim=-1)
            h = h * (1.0 + scale) + shift
        h = self.fc1(F.silu(h))
        h = self.fc2(F.silu(self.norm2(h)))
        return x + h


class EqMFieldNet(nn.Module):
    def __init__(self, dim: int = 32, hidden_dim: int = 128, n_blocks: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, cond_dim=0) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, dim)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(u)
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(F.silu(self.out_norm(h)))


class SemigroupEqMNet(nn.Module):
    def __init__(self, dim: int = 32, hidden_dim: int = 128, n_blocks: int = 4, emb_dim: int = 64):
        super().__init__()
        self.h_emb = SinusoidalEmbedding(emb_dim)
        self.h_mlp = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.in_proj = nn.Linear(dim, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, cond_dim=emb_dim) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, dim)

    def forward(self, u: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        # Smooth log1p scaling gives high resolution across both small h (1/64) and large h (1.0)
        h_feat = torch.log1p(16.0 * h) / math.log(17.0)
        cond = self.h_mlp(self.h_emb(h_feat))
        x = self.in_proj(u)
        for blk in self.blocks:
            x = blk(x, cond)
        return self.out_proj(F.silu(self.out_norm(x)))


# ==============================================================================
# 5. Schedules c(gamma)
# ==============================================================================

def c_schedule(gamma: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "linear":
        return 1.0 - gamma
    elif mode == "truncated":
        a = 0.8
        return 4.0 * torch.where(gamma <= a, torch.ones_like(gamma), (1.0 - gamma) / (1.0 - a))
    elif mode == "smooth":
        a = 0.8
        r = (1.0 - gamma) / (1.0 - a)
        return 4.0 * r / torch.sqrt(1.0 + r * r)
    elif mode == "finite_time":
        return 2.0 * torch.sqrt((1.0 - gamma).clamp(min=0.0))
    else:
        raise ValueError(mode)


# ==============================================================================
# 6. Training Routines
# ==============================================================================

def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995):
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


def train_standard_eqm(dataset: EmbeddedManifoldDataset, c_mode: str, n_steps: int = 3500,
                       batch_size: int = 256, lr: float = 1.5e-3):
    model = EqMFieldNet(dim=dataset.d_ambient)
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)

    t0 = time.time()
    for _ in range(n_steps):
        x = dataset.sample(batch_size)
        eps = torch.randn_like(x)
        gamma = torch.rand(batch_size)
        x_g = gamma[:, None] * x + (1.0 - gamma[:, None]) * eps
        target = c_schedule(gamma, c_mode)[:, None] * (eps - x)

        loss = F.mse_loss(model(x_g), target)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema(ema, model, decay=0.995)

    return ema.eval(), time.time() - t0


def train_sf_eqm_rg(dataset: EmbeddedManifoldDataset, c_mode: str = "finite_time",
                    use_ot: bool = False, n_steps: int = 3500, batch_size: int = 256, lr: float = 1.5e-3):
    """
    Unconditionally Contractive Finite-Step Renormalization Semigroup EqM (SF-EqM).
    Covers ALL dyadic scales h in {1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1.0} via
      F(u, 2h) = 0.5 * ( F_ema(u, h) + F_ema(u - h * F_ema(u, h), h) )
    seeded at base scale h_min = 1/128 using Heun bootstrap from F_ema(u, 0),
    plus exact equilibrium anchoring F(x, h) = 0 on clean manifold points (gamma = 1).
    """
    model = SemigroupEqMNet(dim=dataset.d_ambient)
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)

    # Half-step levels: 2*h_half covers {1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1.0}!
    dyadic_half = torch.tensor([1.0 / 128, 1.0 / 64, 1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0 / 2])
    n_eqm = 128   # h = 0 boundary anchor
    n_rg = 128    # semigroup RG doubling

    t0 = time.time()
    for step in range(n_steps):
        x = dataset.sample(batch_size)
        eps = torch.randn_like(x)
        if use_ot:
            x, eps = minibatch_ot_pair(x, eps)

        gamma = torch.rand(batch_size)
        x_g = gamma[:, None] * x + (1.0 - gamma[:, None]) * eps
        v_eq = c_schedule(gamma, c_mode)[:, None] * (eps - x)

        # 1) Boundary EqM loss at h = 0
        pred_0 = model(x_g[:n_eqm], torch.zeros(n_eqm))
        loss_0 = F.mse_loss(pred_0, v_eq[:n_eqm])

        # 2) Finite-Step Renormalization Semigroup loss: Phi_{2h} = Phi_h o Phi_h
        max_lvl = min(len(dyadic_half), 1 + int(step / (0.045 * n_steps)))
        idx = torch.randint(0, max_lvl, (n_rg,))
        h_half = dyadic_half[idx]
        h_src = torch.where(idx == 0, torch.zeros_like(h_half), h_half)
        u_rg = x_g[n_eqm:]

        with torch.no_grad():
            f1 = ema(u_rg, h_src)
            u_mid = u_rg - h_half[:, None] * f1
            f2 = ema(u_mid, h_src)
            target_rg = 0.5 * (f1 + f2)

        pred_rg = model(u_rg, 2.0 * h_half)
        loss_rg = F.mse_loss(pred_rg, target_rg)

        # 3) Light Equilibrium Preservation anchor: F(x, h) = 0 for x in M
        h_clean = 2.0 * dyadic_half[torch.randint(0, len(dyadic_half), (16,))]
        loss_clean = (model(x[:16], h_clean) ** 2).mean()

        loss = loss_0 + loss_rg + 0.02 * loss_clean
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema(ema, model, decay=0.993)

    return ema.eval(), time.time() - t0


def train_sf_eqm_jvp(dataset: EmbeddedManifoldDataset, n_steps: int = 2000,
                     batch_size: int = 256, lr: float = 1.5e-3):
    """Ablation: Differential Lie-Semigroup PDE via JVP (demonstrates Theorem 4 stiffness instability)."""
    model = SemigroupEqMNet(dim=dataset.d_ambient)
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)
    n_zero = 96
    n_jvp = batch_size - n_zero
    t0 = time.time()

    for step in range(n_steps):
        x = dataset.sample(batch_size)
        eps = torch.randn_like(x)
        gamma = torch.rand(batch_size)
        x_g = gamma[:, None] * x + (1.0 - gamma[:, None]) * eps
        v_eq = c_schedule(gamma, "finite_time")[:, None] * (eps - x)

        pred_0 = model(x_g[:n_zero], torch.zeros(n_zero))
        err0 = ((pred_0 - v_eq[:n_zero]) ** 2).mean(dim=-1)

        warmup = min(1.0, (step + 1) / (0.15 * n_steps))
        h_j = torch.rand(n_jvp) * warmup
        def fn(u_in, h_in):
            return model(u_in, h_in)
        F_pred, dF_dtau = torch.func.jvp(fn, (x_g[n_zero:], h_j), (v_eq[n_zero:], torch.ones_like(h_j)))
        target_j = (v_eq[n_zero:] - h_j[:, None] * dF_dtau).detach()
        errj = ((F_pred - target_j) ** 2).mean(dim=-1)

        err_all = torch.cat([err0, errj], dim=0)
        loss = (err_all / (err_all.detach() + 0.05) ** 0.5).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema(ema, model, decay=0.995)

    return ema.eval(), time.time() - t0


# ==============================================================================
# 7. Samplers
# ==============================================================================

@torch.no_grad()
def sample_eqm_gd(model, z0: torch.Tensor, steps: int, eta: float, mu: float = 0.0) -> torch.Tensor:
    x = z0.clone()
    x_last = x.clone()
    for _ in range(steps):
        grad = model(x + mu * (x - x_last))
        x_last = x
        x = x - eta * grad
    return x


@torch.no_grad()
def sample_sf_eqm(model, z0: torch.Tensor, steps: int, total_horizon: float = 1.0) -> torch.Tensor:
    x = z0.clone()
    h_val = total_horizon / steps
    h = torch.full((x.shape[0],), h_val)
    for _ in range(steps):
        x = x - h_val * model(x, h)
    return x


def tune_and_eval_baseline(model, z0_eval: torch.Tensor, real_eval: torch.Tensor,
                           dataset: EmbeddedManifoldDataset, c_mode: str, nfe: int):
    if c_mode == "linear":
        etas = [t / nfe for t in [0.9, 1.5, 2.5, 4.0, 5.5]]
        mus = [0.0, 0.35] if nfe >= 4 else [0.0]
    elif c_mode in ("truncated", "smooth"):
        etas = [t / nfe for t in [0.25, 0.4, 0.55, 0.75, 1.0]]
        mus = [0.0, 0.35] if nfe >= 4 else [0.0]
    elif c_mode == "finite_time":
        etas = [t / nfe for t in [0.7, 0.9, 1.0, 1.15]]
        mus = [0.0, 0.35] if nfe >= 4 else [0.0]
    else:
        raise ValueError(c_mode)

    best_gen, best_w2 = None, float("inf")
    for mu in mus:
        for eta in etas:
            gen = sample_eqm_gd(model, z0_eval, steps=nfe, eta=eta, mu=mu)
            if not torch.isfinite(gen).all() or gen.abs().max() > 50.0:
                continue
            w2 = evaluate_samples(gen, real_eval, dataset, fast=True)["W2_amb"]
            if w2 < best_w2:
                best_w2 = w2
                best_gen = gen
    return evaluate_samples(best_gen, real_eval, dataset, fast=False)


# ==============================================================================
# 8. Main Benchmark Runner
# ==============================================================================

def run_benchmark(shape: str, d_ambient: int = 32, n_steps: int = 3500, include_jvp: bool = True):
    dataset = EmbeddedManifoldDataset(shape, d_ambient=d_ambient, seed=123)
    print(f"\n{'=' * 90}")
    print(f"BENCHMARK: {dataset.name} (d={d_ambient}, k=2, m={d_ambient-2}, n_steps={n_steps})")
    print(f"{'=' * 90}", flush=True)

    eval_gen = torch.Generator().manual_seed(999)
    real_eval = dataset.sample(800, generator=eval_gen)
    z0_eval = torch.randn(800, dataset.d_ambient, generator=eval_gen)

    specs = [
        ("EqM-Linear",       "base", "linear",      lambda: train_standard_eqm(dataset, "linear", n_steps=n_steps)),
        ("EqM-Truncated",    "base", "truncated",   lambda: train_standard_eqm(dataset, "truncated", n_steps=n_steps)),
        ("EqM-Smooth",       "base", "smooth",      lambda: train_standard_eqm(dataset, "smooth", n_steps=n_steps)),
        ("FT-EqM (c* only)", "base", "finite_time", lambda: train_standard_eqm(dataset, "finite_time", n_steps=n_steps)),
        ("RG-EqM-Linear",    "semi", 1.0,           lambda: train_sf_eqm_rg(dataset, c_mode="linear", use_ot=False, n_steps=n_steps)),
    ]
    if include_jvp:
        specs.append(("SF-EqM-JVP (Abl.)", "semi", 1.0, lambda: train_sf_eqm_jvp(dataset, n_steps=2000)))
    specs.extend([
        ("SF-EqM (Ours)",    "semi", 1.0,           lambda: train_sf_eqm_rg(dataset, c_mode="finite_time", use_ot=False, n_steps=n_steps)),
        ("OT-SF-EqM (Ours)", "semi", 1.0,           lambda: train_sf_eqm_rg(dataset, c_mode="finite_time", use_ot=True, n_steps=n_steps)),
    ])

    models = {}
    for name, kind, arg, fn in specs:
        torch.manual_seed(42)
        m, dt = fn()
        models[name] = (m, kind, arg)
        print(f"  Trained {name:18s} | params={sum(p.numel() for p in m.parameters()):,} | time={dt:.1f}s", flush=True)

    nfes = [1, 2, 4, 8, 16, 32, 64]
    results = {}

    print("\n--- Ambient Sinkhorn W2 (lower is better) ---")
    header = f"{'Method':18s} | " + " | ".join([f"NFE={k:2d}" for k in nfes])
    print(header)
    print("-" * len(header))

    for name, (m, kind, arg) in models.items():
        results[name] = {}
        row = []
        for k in nfes:
            if kind == "semi":
                gen = sample_sf_eqm(m, z0_eval, steps=k, total_horizon=arg)
                met = evaluate_samples(gen, real_eval, dataset, fast=False)
            else:
                met = tune_and_eval_baseline(m, z0_eval, real_eval, dataset, arg, k)
            results[name][k] = met
            row.append(f"{met['W2_amb']:.3f}")
        print(f"{name:18s} | " + " | ".join(row), flush=True)

    print("\n--- Detailed Metrics at K=1, 2, 4, 8, 64 ---")
    for k in [1, 2, 4, 8, 64]:
        print(f"\n  [NFE = {k}]")
        print(f"  {'Method':18s} | {'W2_amb':>7s} | {'W2_int':>7s} | {'MMD2':>8s} | {'OffMan':>7s} | {'VarRat':>7s}")
        for name in models:
            met = results[name][k]
            print(f"  {name:18s} | {met['W2_amb']:7.4f} | {met['W2_int']:7.4f} | {met['MMD2']:8.5f} | {met['off_man']:7.4f} | {met['var_ratio']:7.4f}")

    # Blind Partial Denoising Test on 8gaussians_32d
    if dataset.name == "8gaussians_32d":
        print("\n--- Blind Partial Denoising (Unknown gamma_0 -> Clean Manifold, W2_amb) ---")
        print(f"  {'gamma_0':>7s} | {'SF-EqM (1)':>10s} | {'SF-EqM (2)':>10s} | {'SF-EqM (4)':>10s} | {'OT-SF (2)':>10s} | {'Trunc (4)':>10s} | {'Trunc (32)':>10s}")
        blind_results = {}
        for g0 in [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]:
            x_clean = dataset.sample(600, generator=torch.Generator().manual_seed(777))
            eps = torch.randn(600, dataset.d_ambient, generator=torch.Generator().manual_seed(888))
            x_init = g0 * x_clean + (1.0 - g0) * eps
            vals = {
                "SF-1":     evaluate_samples(sample_sf_eqm(models["SF-EqM (Ours)"][0], x_init, 1), real_eval, dataset, True)["W2_amb"],
                "SF-2":     evaluate_samples(sample_sf_eqm(models["SF-EqM (Ours)"][0], x_init, 2), real_eval, dataset, True)["W2_amb"],
                "SF-4":     evaluate_samples(sample_sf_eqm(models["SF-EqM (Ours)"][0], x_init, 4), real_eval, dataset, True)["W2_amb"],
                "OT-SF-2":  evaluate_samples(sample_sf_eqm(models["OT-SF-EqM (Ours)"][0], x_init, 2), real_eval, dataset, True)["W2_amb"],
                "Trunc-4":  evaluate_samples(sample_eqm_gd(models["EqM-Truncated"][0], x_init, 4, eta=0.14, mu=0.35), real_eval, dataset, True)["W2_amb"],
                "Trunc-32": evaluate_samples(sample_eqm_gd(models["EqM-Truncated"][0], x_init, 32, eta=0.017, mu=0.35), real_eval, dataset, True)["W2_amb"],
            }
            blind_results[str(g0)] = vals
            print(f"  {g0:7.1f} | {vals['SF-1']:10.4f} | {vals['SF-2']:10.4f} | {vals['SF-4']:10.4f} | {vals['OT-SF-2']:10.4f} | {vals['Trunc-4']:10.4f} | {vals['Trunc-32']:10.4f}", flush=True)
        results["blind_denoising"] = blind_results

    return results


if __name__ == "__main__":
    all_results = {}
    all_results["8gaussians_32d"] = run_benchmark("8gaussians", d_ambient=32, n_steps=3500, include_jvp=True)
    all_results["swissroll_32d"] = run_benchmark("swissroll", d_ambient=32, n_steps=3500, include_jvp=False)
    all_results["8gaussians_64d"] = run_benchmark("8gaussians", d_ambient=64, n_steps=3500, include_jvp=False)

    with open("code/experiments/final_benchmark_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved final results to code/experiments/final_benchmark_results.json")
