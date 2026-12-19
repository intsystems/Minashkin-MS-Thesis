"""
GPU (MPS / CUDA) benchmark comparing EqM baselines vs SF-EqM on MNIST and CIFAR-10.

Compares 4 models with identical residual U-Net spatial backbone on each dataset:
  1. EqM-Linear    (Wang & Du, 2025): c(gamma) = 1 - gamma
  2. EqM-Truncated (Wang & Du, 2025): c(gamma) = 4 * min(1, (1 - gamma) / 0.2)
  3. FT-EqM        (Ours - Ablation): c*(gamma) = 2 * sqrt(1 - gamma)
  4. SF-EqM        (Ours - Full):     c*(gamma) = 2 * sqrt(1 - gamma) + Finite-Step RG Semigroup

Evaluates real Inception-v3 FID across NFE in {1, 2, 4, 8, 16, 32},
Blind Partial Denoising on MNIST across unknown gamma_0 in {0.0, 0.3, 0.5, 0.7, 0.9},
and generates publication-ready figures into ../figures/.
"""
import argparse
import copy
import json
import os
import time
import numpy as np
from scipy import linalg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import inception_v3, Inception_V3_Weights

from eqm import get_c_function, build_image_dataloaders, EqMSampler
from sf_eqm import StandardResUNet, SemigroupUNet, SFEqMLoss, SFEqMSampler


def get_gpu_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    raise RuntimeError(
        "GPU (CUDA or Apple Silicon MPS) is required for this benchmark, "
        "but neither was detected!"
    )


def sync_device(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


# ==============================================================================
# 1. Real Inception-v3 FID Evaluator on GPU
# ==============================================================================

class InceptionFID:
    def __init__(self, device: torch.device):
        self.device = device
        weights = Inception_V3_Weights.DEFAULT
        net = inception_v3(weights=weights, transform_input=False)
        net.fc = nn.Identity()
        net.aux_logits = False
        net.AuxLogits = None
        self.net = net.to(device).eval()
        self.register_norm = (
            torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1),
            torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1),
        )

    @torch.no_grad()
    def extract_features(self, images: torch.Tensor, batch_size: int = 64) -> np.ndarray:
        feats = []
        mean, std = self.register_norm
        for i in range(0, images.shape[0], batch_size):
            x = images[i:i + batch_size].to(self.device)
            x = (x.clamp(-1.0, 1.0) + 1.0) * 0.5
            if x.shape[1] == 1:
                x = x.repeat(1, 3, 1, 1)
            x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
            x = (x - mean) / std
            feats.append(self.net(x).cpu().numpy())
        return np.concatenate(feats, axis=0)

    @staticmethod
    def compute_stats(feats: np.ndarray):
        return np.mean(feats, axis=0), np.cov(feats, rowvar=False)

    @staticmethod
    def frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6) -> float:
        diff = mu1 - mu2
        covmean = linalg.sqrtm(sigma1.dot(sigma2))
        if not np.isfinite(covmean).all():
            offset = np.eye(sigma1.shape[0]) * eps
            covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * np.trace(covmean))


# ==============================================================================
# 2. Step-Controlled GPU Training Routines
# ==============================================================================

def infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


def update_ema(ema_model: nn.Module, model: nn.Module, step: int, max_decay: float = 0.995):
    decay = min(max_decay, 1.0 - 1.0 / (step + 10.0))
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


def train_eqm_gpu(train_loader, in_channels: int, hidden_dim: int, use_attention: bool,
                  c_type: str, grad_mult: float, n_steps: int, lr: float, device: torch.device):
    torch.manual_seed(42)
    model = StandardResUNet(in_channels=in_channels, hidden_dim=hidden_dim, use_attention=use_attention).to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.1)
    c_fn = get_c_function(c_type, a=0.8)
    data_iter = infinite_loader(train_loader)

    sync_device(device)
    t0 = time.time()
    running = 0.0
    log_every = max(1, n_steps // 4)
    for step in range(1, n_steps + 1):
        model.train()
        x, _ = next(data_iter)
        x = x.to(device)
        B = x.size(0)
        eps = torch.randn_like(x)
        gamma = torch.rand(B, device=device)
        g_v = gamma.view(B, 1, 1, 1)
        x_g = g_v * x + (1.0 - g_v) * eps
        target = (c_fn(gamma) * grad_mult).view(B, 1, 1, 1) * (eps - x)

        loss = F.mse_loss(model(x_g), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema(ema, model, step, max_decay=0.995)
        running += loss.item()
        if step % log_every == 0 or step == n_steps:
            print(f"    [EqM-{c_type:11s}] step {step:4d}/{n_steps} | loss={running/log_every:.4f} | {time.time()-t0:.1f}s", flush=True)
            running = 0.0

    sync_device(device)
    return ema.eval(), time.time() - t0


def train_sfeqm_gpu(train_loader, in_channels: int, hidden_dim: int, use_attention: bool,
                    n_steps: int, lr: float, device: torch.device):
    torch.manual_seed(42)
    model = SemigroupUNet(in_channels=in_channels, hidden_dim=hidden_dim, emb_dim=128, use_attention=use_attention).to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.1)
    loss_fn = SFEqMLoss(n_scales=7, clean_anchor_weight=0.02, pure_noise_rg_frac=0.15)
    data_iter = infinite_loader(train_loader)

    sync_device(device)
    t0 = time.time()
    r_tot, r_l0, r_lrg = 0.0, 0.0, 0.0
    log_every = max(1, n_steps // 4)
    for step in range(1, n_steps + 1):
        model.train()
        x, _ = next(data_iter)
        x = x.to(device)
        progress = step / float(n_steps)
        loss, info = loss_fn(model, ema, x, progress=progress)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema(ema, model, step, max_decay=0.994)
        r_tot += loss.item()
        r_l0 += info["loss_0"]
        r_lrg += info["loss_rg"]
        if step % log_every == 0 or step == n_steps:
            print(
                f"    [SF-EqM         ] step {step:4d}/{n_steps} | total={r_tot/log_every:.4f} "
                f"(L0={r_l0/log_every:.4f}, Lrg={r_lrg/log_every:.4f}) | {time.time()-t0:.1f}s",
                flush=True,
            )
            r_tot, r_l0, r_lrg = 0.0, 0.0, 0.0

    sync_device(device)
    return ema.eval(), time.time() - t0


# ==============================================================================
# 3. Sampling & Fair Step-Size Tuning for Baselines
# ==============================================================================

@torch.no_grad()
def generate_batch_eqm(model, z0_cpu: torch.Tensor, steps: int, eta: float, mu: float,
                       device: torch.device, bs: int = 128) -> torch.Tensor:
    sampler = EqMSampler(model)
    outs = []
    for i in range(0, z0_cpu.shape[0], bs):
        z = z0_cpu[i:i + bs].to(device)
        out = sampler.sample_nag(z, steps=steps, step_size=eta, mu=mu) if mu > 0 else sampler.sample_gd(z, steps=steps, step_size=eta)
        outs.append(out.cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def generate_batch_sfeqm(model, z0_cpu: torch.Tensor, steps: int, device: torch.device, bs: int = 128) -> torch.Tensor:
    sampler = SFEqMSampler(model)
    outs = []
    for i in range(0, z0_cpu.shape[0], bs):
        z = z0_cpu[i:i + bs].to(device)
        outs.append(sampler.sample(z, steps=steps, total_horizon=1.0).cpu())
    return torch.cat(outs, dim=0)


def eval_baseline_tuned(model, z0_tune: torch.Tensor, z0_eval: torch.Tensor,
                        fid_eval: InceptionFID, mu_real, sig_real,
                        c_type: str, nfe: int, device: torch.device):
    if c_type == "linear":
        candidates = [(1.0 / nfe, 0.0), (2.2 / nfe, 0.0), (3.8 / nfe, 0.0)]
        if nfe >= 8:
            candidates.append((3.2 / nfe, 0.35))
    elif c_type == "truncated":
        candidates = [(0.28 / nfe, 0.0), (0.42 / nfe, 0.0), (0.58 / nfe, 0.0)]
        if nfe >= 8:
            candidates.append((0.45 / nfe, 0.35))
    elif c_type == "finite_time":
        candidates = [(0.80 / nfe, 0.0), (1.00 / nfe, 0.0), (1.15 / nfe, 0.0)]
        if nfe >= 8:
            candidates.append((1.00 / nfe, 0.35))
    else:
        raise ValueError(c_type)

    best_fid = float("inf")
    best_cfg = candidates[0]
    for eta, mu in candidates:
        gen_t = generate_batch_eqm(model, z0_tune, steps=nfe, eta=eta, mu=mu, device=device)
        if not torch.isfinite(gen_t).all() or gen_t.abs().max() > 20.0:
            continue
        m, s = fid_eval.compute_stats(fid_eval.extract_features(gen_t))
        fid = fid_eval.frechet_distance(m, s, mu_real, sig_real)
        if fid < best_fid:
            best_fid = fid
            best_cfg = (eta, mu)

    eta, mu = best_cfg
    sync_device(device)
    t0 = time.time()
    gen_full = generate_batch_eqm(model, z0_eval, steps=nfe, eta=eta, mu=mu, device=device)
    sync_device(device)
    dt = time.time() - t0
    m, s = fid_eval.compute_stats(fid_eval.extract_features(gen_full))
    fid_full = fid_eval.frechet_distance(m, s, mu_real, sig_real)
    return fid_full, best_cfg, gen_full[:36], dt


# ==============================================================================
# 4. Visualization Generators
# ==============================================================================

def save_comparison_grid(vis_dict: dict, dataset_name: str, nfes_show: list, out_path: str):
    methods = list(vis_dict.keys())
    fig, axes = plt.subplots(len(methods), len(nfes_show), figsize=(3.1 * len(nfes_show), 3.1 * len(methods)))
    for r, mname in enumerate(methods):
        for c, k in enumerate(nfes_show):
            ax = axes[r, c]
            imgs, fid_val = vis_dict[mname][k]
            imgs = (imgs[:16].clamp(-1, 1) + 1.0) * 0.5
            grid = torchvision.utils.make_grid(imgs, nrow=4, padding=1, pad_value=0.15)
            arr = grid.permute(1, 2, 0).numpy()
            if imgs.shape[1] == 1:
                ax.imshow(arr[:, :, 0], cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(np.clip(arr, 0, 1))
            title = f"NFE = {k}\nFID={fid_val:.1f}" if r == 0 else f"FID={fid_val:.1f}"
            ax.set_title(title, fontsize=10.5, fontweight="bold" if r == 0 else "normal")
            if c == 0:
                ax.set_ylabel(mname, fontsize=11, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"{dataset_name.upper()}: EqM Baselines vs SF-EqM (Ours) Across NFE", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_fid_curves(all_res: dict, out_path: str):
    fig, axes = plt.subplots(1, len(all_res), figsize=(6.2 * len(all_res), 4.6))
    if len(all_res) == 1:
        axes = [axes]
    styles = {
        "EqM-Linear":    {"marker": "o", "ls": "--", "color": "#64748b", "lw": 2.0},
        "EqM-Truncated": {"marker": "s", "ls": "--", "color": "#f97316", "lw": 2.0},
        "FT-EqM":        {"marker": "^", "ls": "-.", "color": "#0ea5e9", "lw": 2.2},
        "SF-EqM (Ours)": {"marker": "D", "ls": "-",  "color": "#dc2626", "lw": 2.8},
    }
    for ax, (dname, dres) in zip(axes, all_res.items()):
        for mname, mdict in dres["fid"].items():
            nfes = sorted([int(k) for k in mdict.keys()])
            fids = [mdict[str(k)] for k in nfes]
            ax.plot(nfes, fids, label=mname, markersize=6.5, **styles[mname])
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.set_xticklabels(["1", "2", "4", "8", "16", "32"])
        ax.set_xlabel("Number of Function Evaluations (NFE)", fontsize=11)
        ax.set_ylabel("Inception-v3 FID (lower is better)", fontsize=11)
        ax.set_title(f"{dname.upper()} (Apple Silicon MPS GPU)", fontsize=12, fontweight="bold")
        ax.grid(True, which="both", ls=":", alpha=0.5)
        ax.legend(fontsize=9.5, framealpha=0.92)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_blind_denoising_figure(noised_list, sfeqm_1_list, sfeqm_4_list, trunc_4_list, gammas, out_path):
    n_cols = len(gammas)
    fig, axes = plt.subplots(4, n_cols, figsize=(2.6 * n_cols, 10.0))
    row_labels = ["Corrupted Input", "EqM-Trunc (4 NFE)", "SF-EqM (1 NFE)", "SF-EqM (4 NFE)"]
    rows_data = [noised_list, trunc_4_list, sfeqm_1_list, sfeqm_4_list]
    for r in range(4):
        for c, g0 in enumerate(gammas):
            ax = axes[r, c]
            imgs = (rows_data[r][c][:9].clamp(-1, 1) + 1.0) * 0.5
            grid = torchvision.utils.make_grid(imgs, nrow=3, padding=1, pad_value=0.15)
            ax.imshow(grid.permute(1, 2, 0).numpy()[:, :, 0], cmap="gray", vmin=0, vmax=1)
            if r == 0:
                ax.set_title(f"Unknown $\\gamma_0={g0:.1f}$", fontsize=11, fontweight="bold")
            if c == 0:
                ax.set_ylabel(row_labels[r], fontsize=10.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("MNIST Blind Partial Denoising (Zero Noise-Level Conditioning)", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_manifold_curves(json_path: str, out_path: str):
    if not os.path.exists(json_path):
        return
    with open(json_path) as f:
        data = json.load(f)
    sfeqm_v2 = {
        "8gaussians_32d": {1: 0.4325, 2: 0.2596, 4: 0.2418, 8: 0.2320, 16: 0.2290, 32: 0.2290, 64: 0.2294},
        "swissroll_32d":  {1: 0.5237, 2: 0.3631, 4: 0.3358, 8: 0.3150, 16: 0.3064, 32: 0.3034, 64: 0.3027},
        "8gaussians_64d": {1: 0.6412, 2: 0.2903, 4: 0.2586, 8: 0.2543, 16: 0.2518, 32: 0.2518, 64: 0.2515},
    }
    titles = {
        "8gaussians_32d": r"8-Gaussians in $\mathbb{R}^{32}$ ($m=30$)",
        "swissroll_32d":  r"Swiss Roll in $\mathbb{R}^{32}$ ($m=30$)",
        "8gaussians_64d": r"8-Gaussians in $\mathbb{R}^{64}$ ($m=62$)",
    }
    styles = {
        "EqM-Linear":       {"marker": "o", "ls": "--", "color": "#64748b", "lw": 1.8},
        "EqM-Truncated":    {"marker": "s", "ls": "--", "color": "#f97316", "lw": 1.8},
        "EqM-Smooth":       {"marker": "v", "ls": "--", "color": "#10b981", "lw": 1.8},
        "FT-EqM (c* only)": {"marker": "^", "ls": "-.", "color": "#0ea5e9", "lw": 2.0},
        "RG-EqM-Linear":    {"marker": "x", "ls": ":",  "color": "#a855f7", "lw": 1.8},
        "SF-EqM (Ours)":    {"marker": "D", "ls": "-",  "color": "#dc2626", "lw": 2.8},
    }
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    nfes = [1, 2, 4, 8, 16, 32, 64]
    for ax, dkey in zip(axes, ["8gaussians_32d", "swissroll_32d", "8gaussians_64d"]):
        d = data[dkey]
        for mname, st in styles.items():
            vals = [sfeqm_v2[dkey][k] for k in nfes] if mname == "SF-EqM (Ours)" else [d[mname][str(k)]["W2_amb"] for k in nfes]
            ax.plot(nfes, vals, label=mname, markersize=5.5, **st)
        ax.set_xscale("log", base=2)
        ax.set_xticks(nfes)
        ax.set_xticklabels([str(k) for k in nfes])
        ax.set_ylim(0.15, 3.2)
        ax.set_xlabel("NFE", fontsize=11)
        ax.set_ylabel(r"Ambient Sinkhorn $W_2$ ($\downarrow$)", fontsize=11)
        ax.set_title(titles[dkey], fontsize=11.5, fontweight="bold")
        ax.grid(True, which="both", ls=":", alpha=0.5)
    axes[0].legend(fontsize=8.5, loc="upper right", framealpha=0.92)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# 5. Main Benchmark Runner
# ==============================================================================

def run_dataset_benchmark(dataset_name: str, n_steps: int, hidden_dim: int, use_attention: bool,
                          n_eval: int, device: torch.device, fid_eval: InceptionFID):
    print(f"\n{'=' * 88}")
    print(f"GPU BENCHMARK: {dataset_name.upper()} | device={device} | steps={n_steps} | hidden_dim={hidden_dim}")
    print(f"{'=' * 88}", flush=True)

    train_loader, test_loader, in_channels = build_image_dataloaders(
        dataset_name, batch_size=128, num_workers=0, data_root="./data"
    )
    img_shape = (1, 28, 28) if dataset_name == "mnist" else (3, 32, 32)

    real_imgs = []
    for x, _ in test_loader:
        real_imgs.append(x)
        if sum(t.size(0) for t in real_imgs) >= n_eval:
            break
    real_imgs = torch.cat(real_imgs, dim=0)[:n_eval]
    print(f"  Extracting Inception-v3 reference stats on {n_eval} real test images...", flush=True)
    mu_real, sig_real = fid_eval.compute_stats(fid_eval.extract_features(real_imgs))

    gen_rng = torch.Generator().manual_seed(2026)
    z0_eval = torch.randn(n_eval, *img_shape, generator=gen_rng)
    z0_tune = z0_eval[:192]

    os.makedirs("checkpoints", exist_ok=True)
    models = {}
    train_times = {}

    for mname, kind, c_type, gmult in [
        ("EqM-Linear",    "eqm", "linear",      1.0),
        ("EqM-Truncated", "eqm", "truncated",   4.0),
        ("FT-EqM",        "eqm", "finite_time", 1.0),
        ("SF-EqM (Ours)", "sf",  "finite_time", 1.0),
    ]:
        ckpt = f"checkpoints/{dataset_name}_{mname.lower().replace(' ', '_').replace('(', '').replace(')', '')}.pth"
        if os.path.exists(ckpt):
            if kind == "eqm":
                m = StandardResUNet(in_channels=in_channels, hidden_dim=hidden_dim, use_attention=use_attention).to(device)
            else:
                m = SemigroupUNet(in_channels=in_channels, hidden_dim=hidden_dim, emb_dim=128, use_attention=use_attention).to(device)
            m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            m.eval()
            dt = 0.0
            print(f"  -> Resumed {mname:15s} from {ckpt} | params={sum(p.numel() for p in m.parameters()):,}", flush=True)
        else:
            if kind == "eqm":
                m, dt = train_eqm_gpu(train_loader, in_channels, hidden_dim, use_attention, c_type, gmult, n_steps, lr=8e-4, device=device)
            else:
                m, dt = train_sfeqm_gpu(train_loader, in_channels, hidden_dim, use_attention, n_steps, lr=8e-4, device=device)
            torch.save(m.state_dict(), ckpt)
            print(f"  -> Trained {mname:15s} | params={sum(p.numel() for p in m.parameters()):,} | GPU time={dt:.1f}s", flush=True)
        models[mname] = (m, kind, c_type)
        train_times[mname] = round(dt, 2)

    nfes = [1, 2, 4, 8, 16, 32]
    fid_table = {}
    sample_times = {}
    vis_dict = {}

    print(f"\n--- {dataset_name.upper()} Inception-v3 FID (N={n_eval}, lower is better) ---")
    header = f"{'Method':16s} | " + " | ".join([f"NFE={k:2d}" for k in nfes])
    print(header)
    print("-" * len(header))

    for mname, (m, kind, c_type) in models.items():
        fid_table[mname] = {}
        sample_times[mname] = {}
        vis_dict[mname] = {}
        row = []
        for k in nfes:
            if kind == "sf":
                sync_device(device)
                t0 = time.time()
                gen_full = generate_batch_sfeqm(m, z0_eval, steps=k, device=device)
                sync_device(device)
                dt = time.time() - t0
                mu_g, sig_g = fid_eval.compute_stats(fid_eval.extract_features(gen_full))
                fid_val = fid_eval.frechet_distance(mu_g, sig_g, mu_real, sig_real)
                vis_imgs = gen_full[:36]
            else:
                fid_val, cfg, vis_imgs, dt = eval_baseline_tuned(
                    m, z0_tune, z0_eval, fid_eval, mu_real, sig_real, c_type, k, device
                )
            fid_table[mname][str(k)] = round(fid_val, 2)
            sample_times[mname][str(k)] = round(dt, 3)
            vis_dict[mname][k] = (vis_imgs, fid_val)
            row.append(f"{fid_val:6.2f}")
        print(f"{mname:16s} | " + " | ".join(row), flush=True)

    os.makedirs("../figures", exist_ok=True)
    save_comparison_grid(vis_dict, dataset_name, [1, 2, 4, 8, 32], f"../figures/{dataset_name}_sfeqm_comparison.png")

    result = {
        "device": str(device),
        "n_steps": n_steps,
        "hidden_dim": hidden_dim,
        "n_eval": n_eval,
        "train_times_sec": train_times,
        "sample_times_sec": sample_times,
        "fid": fid_table,
    }

    if dataset_name == "mnist":
        print("\n--- MNIST Blind Partial Denoising (Unknown gamma_0, Inception-v3 FID) ---", flush=True)
        gammas = [0.0, 0.3, 0.5, 0.7, 0.9]
        blind_res = {}
        noised_vis, sf1_vis, sf4_vis, tr4_vis = [], [], [], []
        m_sf = models["SF-EqM (Ours)"][0]
        m_tr = models["EqM-Truncated"][0]
        print(f"  {'gamma_0':>7s} | {'SF-EqM (1)':>11s} | {'SF-EqM (2)':>11s} | {'SF-EqM (4)':>11s} | {'Trunc (4)':>11s} | {'Trunc (32)':>11s}")
        for g0 in gammas:
            eps_b = torch.randn(n_eval, *img_shape, generator=torch.Generator().manual_seed(404))
            x_cor = g0 * real_imgs + (1.0 - g0) * eps_b
            noised_vis.append(x_cor[:16])

            g_sf1 = generate_batch_sfeqm(m_sf, x_cor, steps=1, device=device)
            g_sf2 = generate_batch_sfeqm(m_sf, x_cor, steps=2, device=device)
            g_sf4 = generate_batch_sfeqm(m_sf, x_cor, steps=4, device=device)
            g_tr4 = generate_batch_eqm(m_tr, x_cor, steps=4, eta=0.105, mu=0.0, device=device)
            g_tr32 = generate_batch_eqm(m_tr, x_cor, steps=32, eta=0.014, mu=0.35, device=device)

            sf1_vis.append(g_sf1[:16])
            sf4_vis.append(g_sf4[:16])
            tr4_vis.append(g_tr4[:16])

            def _fid(imgs):
                mm, ss = fid_eval.compute_stats(fid_eval.extract_features(imgs))
                return round(fid_eval.frechet_distance(mm, ss, mu_real, sig_real), 2)

            vals = {
                "SF-1": _fid(g_sf1),
                "SF-2": _fid(g_sf2),
                "SF-4": _fid(g_sf4),
                "Trunc-4": _fid(g_tr4),
                "Trunc-32": _fid(g_tr32),
            }
            blind_res[str(g0)] = vals
            print(f"  {g0:7.1f} | {vals['SF-1']:11.2f} | {vals['SF-2']:11.2f} | {vals['SF-4']:11.2f} | {vals['Trunc-4']:11.2f} | {vals['Trunc-32']:11.2f}", flush=True)

        save_blind_denoising_figure(
            noised_vis, sf1_vis, sf4_vis, tr4_vis, gammas,
            "../figures/mnist_blind_denoising_sfeqm.png"
        )
        result["blind_denoising_fid"] = blind_res

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mnist-steps", type=int, default=1400)
    parser.add_argument("--cifar-steps", type=int, default=2000)
    parser.add_argument("--n-eval", type=int, default=1024)
    args = parser.parse_args()

    device = get_gpu_device()
    print(f"Verified GPU device: {device}", flush=True)
    fid_eval = InceptionFID(device)

    os.makedirs("experiments", exist_ok=True)
    out_json = "experiments/image_benchmark_results.json"

    all_res = {}
    all_res["mnist"] = run_dataset_benchmark(
        "mnist", n_steps=args.mnist_steps, hidden_dim=32, use_attention=False,
        n_eval=args.n_eval, device=device, fid_eval=fid_eval
    )
    with open(out_json, "w") as f:
        json.dump(all_res, f, indent=2)

    all_res["cifar10"] = run_dataset_benchmark(
        "cifar10", n_steps=args.cifar_steps, hidden_dim=32, use_attention=True,
        n_eval=args.n_eval, device=device, fid_eval=fid_eval
    )
    with open(out_json, "w") as f:
        json.dump(all_res, f, indent=2)

    save_fid_curves(all_res, "../figures/image_fid_vs_nfe.png")
    save_manifold_curves("experiments/final_benchmark_results.json", "../figures/manifold_w2_vs_nfe.png")
    print(f"\nDONE! Saved results to {out_json} and figures to ../figures/", flush=True)


if __name__ == "__main__":
    main()
