import argparse
import os
import torch

from eqm import EqMTrainer, SFEqMTrainer, EqMSampler
from sf_eqm import SFEqMSampler
from visualizations import (
    plot_training_curve,
    visualize_samples,
    visualize_sampling_trajectory_animation,
    compare_step_sizes_animation,
    compare_sampling_algorithms_animation,
    test_partial_denoising,
)


class Config:
    dataset = "mnist"  # "mnist" or "cifar10"
    method = "sf_eqm"  # "eqm" or "sf_eqm"
    batch_size = 128
    num_workers = 0

    model_type = "resunet"  # "resunet", "unet", or "mlp"
    hidden_dim = 64
    emb_dim = 128
    rg_scales = 7
    clean_anchor_weight = 0.02

    epochs = 15
    lr = 3e-4
    grad_clip = 1.0

    c_type = "finite_time"  # "linear", "truncated", "piecewise", "smooth", "finite_time"
    c_a = 0.8
    c_b = 2.0
    grad_multiplier = 1.0

    sample_steps = 4
    step_size = 0.02
    nesterov_mu = 0.35
    adaptive_threshold = 0.05

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )

    n_samples = 64
    log_interval = 20
    vis_interval = 5
    save_dir = "../figures"


def main():
    parser = argparse.ArgumentParser(description="Train EqM or SF-EqM on MNIST/CIFAR-10")
    parser.add_argument("--method", choices=["eqm", "sf_eqm"], default="sf_eqm")
    parser.add_argument("--dataset", choices=["mnist", "cifar10"], default="mnist")
    parser.add_argument("--c-type", choices=["linear", "truncated", "piecewise", "smooth", "finite_time"], default="finite_time")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    config = Config()
    config.method = args.method
    config.dataset = args.dataset
    config.c_type = args.c_type
    config.epochs = args.epochs
    config.hidden_dim = args.hidden_dim
    config.batch_size = args.batch_size
    if config.c_type in ("truncated", "smooth", "piecewise"):
        config.grad_multiplier = 4.0
    os.makedirs(config.save_dir, exist_ok=True)

    print(f"Using device: {config.device}")
    img_shape = (1, 28, 28) if config.dataset == "mnist" else (3, 32, 32)

    if config.method == "sf_eqm":
        trainer = SFEqMTrainer(config)
        print(f"Training SF-EqM on {config.dataset} for {config.epochs} epochs...")
        for epoch in range(config.epochs):
            avg_loss = trainer.train_epoch(epoch)
            print(f"Epoch {epoch}: Loss={avg_loss:.6f}")

        ckpt_path = f"sf_eqm_{config.dataset}.pth"
        torch.save(trainer.ema_model.state_dict(), ckpt_path)
        plot_training_curve(trainer, config)

        sampler = SFEqMSampler(trainer.ema_model)
        init_samples = torch.randn(config.n_samples, *img_shape, device=config.device)
        for k in [1, 2, 4, 8]:
            samples = sampler.sample(init_samples.clone(), steps=k)
            visualize_samples(
                samples,
                f"SF-EqM {config.dataset.upper()} ({k} NFE)",
                f"samples_sfeqm_{config.dataset}_nfe{k}.png",
                config,
            )
        print(f"Saved SF-EqM checkpoint to {ckpt_path} and samples to {config.save_dir}")
    else:
        trainer = EqMTrainer(config)
        print(f"Training EqM ({config.c_type}) on {config.dataset} for {config.epochs} epochs...")
        for epoch in range(config.epochs):
            avg_loss = trainer.train_epoch(epoch)
            if epoch % config.vis_interval == 0:
                avg_grad_norm = trainer.validate()
                print(f"Epoch {epoch}: Loss={avg_loss:.6f}, Grad Norm at Real Data={avg_grad_norm:.6f}")

        ckpt_path = f"eqm_{config.c_type}_{config.dataset}.pth"
        torch.save(trainer.ema_model.state_dict(), ckpt_path)
        plot_training_curve(trainer, config)

        sampler = EqMSampler(trainer.ema_model, config)
        init_samples = torch.randn(config.n_samples, *img_shape, device=config.device)
        samples_gd, trajectory_gd = sampler.sample_gd(init_samples.clone(), steps=50, return_trajectory=True)
        visualize_samples(samples_gd, "Samples - Vanilla GD", "samples_gd.png", config)
        visualize_sampling_trajectory_animation(trajectory_gd, "sampling_trajectory.gif", config)

        samples_nag, _ = sampler.sample_nag(init_samples.clone(), steps=50, return_trajectory=True)
        visualize_samples(samples_nag, "Samples - NAG-GD", "samples_nag.png", config)
        compare_sampling_algorithms_animation(trainer.ema_model, config, init_samples.clone())
        compare_step_sizes_animation(trainer.ema_model, config, init_samples.clone())
        if config.dataset == "mnist":
            test_partial_denoising(trainer.ema_model, config)
        print(f"\nAll results saved to: {config.save_dir}")



if __name__ == "__main__":
    main()
