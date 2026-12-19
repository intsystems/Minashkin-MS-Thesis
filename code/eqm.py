import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import tqdm
from typing import Tuple
import os

from models import UNet, MLPNet
from sf_eqm import (
    c_brachistochrone,
    StandardResUNet,
    SemigroupUNet,
    SFEqMLoss,
    SFEqMSampler,
)


def get_c_function(c_type: str, a: float = 0.8, b: float = 2.0, q: float = 1.0):
    if c_type == "linear":

        def c(gamma):
            return (1 - gamma) ** q

    elif c_type == "truncated":

        def c(gamma):
            return torch.where(
                gamma <= a, torch.ones_like(gamma), (1 - gamma) / (1 - a)
            )

    elif c_type == "piecewise":

        def c(gamma):
            return torch.where(
                gamma <= a, b - (b - 1) / a * gamma, (1 - gamma) / (1 - a)
            )

    elif c_type == "smooth":
        def c(gamma):
            r = (1 - gamma) / (1 - a)
            return r / torch.sqrt(1.0 + r * r)

    elif c_type == "finite_time":
        def c(gamma):
            return c_brachistochrone(gamma, p=0.5)

    else:
        raise ValueError(f"Unknown c_type: {c_type}")

    return c


def build_image_dataloaders(dataset_name: str, batch_size: int, num_workers: int = 2, data_root: str = "./data"):
    dataset_name = dataset_name.lower()
    if dataset_name == "mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ])
        train_dataset = torchvision.datasets.MNIST(
            root=data_root, train=True, download=True, transform=transform
        )
        test_dataset = torchvision.datasets.MNIST(
            root=data_root, train=False, download=True, transform=transform
        )
        in_channels = 1
    elif dataset_name == "cifar10":
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        train_dataset = torchvision.datasets.CIFAR10(
            root=data_root, train=True, download=True, transform=train_transform
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root=data_root, train=False, download=True, transform=test_transform
        )
        in_channels = 3
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, drop_last=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, test_loader, in_channels


class EqMTrainer:
    def __init__(self, config):
        self.config = config
        dataset_name = getattr(config, "dataset", "mnist")
        self.train_loader, self.test_loader, in_channels = build_image_dataloaders(
            dataset_name, config.batch_size, config.num_workers
        )

        if config.model_type == "resunet":
            self.model = StandardResUNet(in_channels=in_channels, hidden_dim=config.hidden_dim).to(config.device)
        elif config.model_type == "unet":
            self.model = UNet(in_channels=in_channels, hidden_dim=config.hidden_dim).to(config.device)
        else:
            self.model = MLPNet(hidden_dim=config.hidden_dim).to(config.device)

        self.ema_model = copy.deepcopy(self.model).eval()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.lr, weight_decay=1e-4)
        self.c_func = get_c_function(config.c_type, config.c_a, config.c_b)
        self.train_losses = []
        self.global_step = 0

    def _update_ema(self):
        decay = min(0.995, 1.0 - 1.0 / (self.global_step + 10.0))
        with torch.no_grad():
            for p_ema, p in zip(self.ema_model.parameters(), self.model.parameters()):
                p_ema.mul_(decay).add_(p, alpha=1.0 - decay)

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0

        pbar = tqdm.tqdm(self.train_loader, desc=f"EqM ({self.config.c_type}) Epoch {epoch}")
        for batch_idx, (data, _) in enumerate(pbar):
            data = data.to(self.config.device)
            batch_size = data.size(0)

            noise = torch.randn_like(data)
            gamma = torch.rand(batch_size, device=self.config.device)
            g_view = gamma.view(-1, 1, 1, 1)
            x_gamma = g_view * data + (1.0 - g_view) * noise

            c_gamma = self.c_func(gamma) * self.config.grad_multiplier
            target = (noise - data) * c_gamma.view(-1, 1, 1, 1)

            pred_gradient = self.model(x_gamma)
            loss = F.mse_loss(pred_gradient, target)

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.optimizer.step()
            self.global_step += 1
            self._update_ema()

            total_loss += loss.item()
            if batch_idx % self.config.log_interval == 0:
                pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        avg_loss = total_loss / len(self.train_loader)
        self.train_losses.append(avg_loss)
        return avg_loss

    def validate(self):
        self.ema_model.eval()
        total_grad_norm = 0.0
        n_batches = 0

        with torch.no_grad():
            for data, _ in self.test_loader:
                data = data.to(self.config.device)
                grad = self.ema_model(data)
                total_grad_norm += grad.flatten(1).norm(dim=1).mean().item()
                n_batches += 1
                if n_batches >= 10:
                    break

        return total_grad_norm / max(1, n_batches)


class SFEqMTrainer:
    """Trainer for Semigroup Finite-Time Equilibrium Matching (SF-EqM)."""
    def __init__(self, config):
        self.config = config
        dataset_name = getattr(config, "dataset", "mnist")
        self.train_loader, self.test_loader, in_channels = build_image_dataloaders(
            dataset_name, config.batch_size, config.num_workers
        )
        self.model = SemigroupUNet(
            in_channels=in_channels,
            hidden_dim=config.hidden_dim,
            emb_dim=getattr(config, "emb_dim", 128),
        ).to(config.device)
        self.ema_model = copy.deepcopy(self.model).eval()
        self.loss_fn = SFEqMLoss(
            n_scales=getattr(config, "rg_scales", 7),
            clean_anchor_weight=getattr(config, "clean_anchor_weight", 0.02),
        )
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.lr, weight_decay=1e-4)
        self.train_losses = []
        self.global_step = 0
        self.total_steps = config.epochs * len(self.train_loader)

    def _update_ema(self):
        decay = min(0.995, 1.0 - 1.0 / (self.global_step + 10.0))
        with torch.no_grad():
            for p_ema, p in zip(self.ema_model.parameters(), self.model.parameters()):
                p_ema.mul_(decay).add_(p, alpha=1.0 - decay)

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0

        pbar = tqdm.tqdm(self.train_loader, desc=f"SF-EqM Epoch {epoch}")
        for batch_idx, (data, _) in enumerate(pbar):
            data = data.to(self.config.device)
            progress = self.global_step / max(1, self.total_steps)

            loss, info = self.loss_fn(self.model, self.ema_model, data, progress=progress)

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.optimizer.step()
            self.global_step += 1
            self._update_ema()

            total_loss += loss.item()
            if batch_idx % self.config.log_interval == 0:
                pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'L0': f"{info['loss_0']:.4f}",
                    'Lrg': f"{info['loss_rg']:.4f}",
                })

        avg_loss = total_loss / len(self.train_loader)
        self.train_losses.append(avg_loss)
        return avg_loss


    def load_checkpoint(self, checkpoint_path):
        """Load model weights from checkpoint."""
        if os.path.exists(checkpoint_path):
            print(f"Loading checkpoint from {checkpoint_path}")
            self.model.load_state_dict(
                torch.load(checkpoint_path, map_location=self.config.device)
            )
            print("Checkpoint loaded successfully")
        else:
            print(
                f"Warning: Checkpoint file {checkpoint_path} not found. Starting from scratch."
            )


class EqMSampler:
    def __init__(self, model, config=None):
        self.model = model
        self.config = config

    def sample_gd(
        self,
        init_samples: torch.Tensor,
        steps: int = None,
        step_size: float = None,
        return_trajectory: bool = False,
    ) -> torch.Tensor:
        if steps is None:
            steps = self.config.sample_steps
        if step_size is None:
            step_size = self.config.step_size

        x = init_samples.clone()
        trajectory = [x.cpu()] if return_trajectory else None

        self.model.eval()
        with torch.no_grad():
            for _ in range(steps):
                grad = self.model(x)
                x = x - step_size * grad
                if return_trajectory:
                    trajectory.append(x.cpu())

        return (x, trajectory) if return_trajectory else x

    def sample_nag(
        self,
        init_samples: torch.Tensor,
        steps: int = None,
        step_size: float = None,
        mu: float = None,
        return_trajectory: bool = False,
    ) -> torch.Tensor:
        if steps is None:
            steps = self.config.sample_steps
        if step_size is None:
            step_size = self.config.step_size
        if mu is None:
            mu = self.config.nesterov_mu

        x = init_samples.clone()
        x_last = x.clone()
        trajectory = [x.cpu()] if return_trajectory else None

        self.model.eval()
        with torch.no_grad():
            for _ in range(steps):
                look_ahead = x + mu * (x - x_last)
                grad = self.model(look_ahead)
                x_last = x
                x = x - step_size * grad
                if return_trajectory:
                    trajectory.append(x.cpu())

        return (x, trajectory) if return_trajectory else x

    def sample_muon(self, init_samples: torch.Tensor, steps: int = None,
                    step_size: float = None, momentum: float = 0.95,
                    return_trajectory: bool = False) -> torch.Tensor:
        if steps is None:
            steps = self.config.sample_steps
        if step_size is None:
            step_size = self.config.step_size

        x = init_samples.clone()
        momentum_buffer = torch.zeros_like(x)
        trajectory = [x.cpu()] if return_trajectory else None

        self.model.eval()
        with torch.no_grad():
            for i in range(steps):
                grad = self.model(x)
                if i > 0 and momentum_buffer.norm() > 1e-8:
                    projection = (grad * momentum_buffer).sum() / (momentum_buffer.norm() ** 2)
                    grad = grad - projection * momentum_buffer
                momentum_buffer = momentum * momentum_buffer + grad
                x = x - step_size * momentum_buffer
                if return_trajectory:
                    trajectory.append(x.cpu())

        return (x, trajectory) if return_trajectory else x

    def sample_adaptive(self, init_samples: torch.Tensor, step_size: float = None,
                        threshold: float = None, max_steps: int = 100) -> Tuple[torch.Tensor, int]:
        if step_size is None:
            step_size = self.config.step_size
        if threshold is None:
            threshold = self.config.adaptive_threshold

        x = init_samples.clone()
        self.model.eval()

        with torch.no_grad():
            for i in range(max_steps):
                grad = self.model(x)
                grad_norm = grad.norm(dim=1).mean().item()
                if grad_norm < threshold:
                    break
                x = x - step_size * grad

        return x, i + 1
