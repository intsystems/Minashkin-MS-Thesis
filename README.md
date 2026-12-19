# Extending Equilibrium Matching

| | |
|---|---|
| **Research Topic** | Extending Equilibrium Matching |
| **Research Type** | Master's Thesis |
| **Authors** | Vladislav Minashkin|
| **Supervisor** | Andrey Grabovoy |

## Abstract

Equilibrium Matching (EqM) has recently emerged as a promising generative framework that learns time-invariant equilibrium dynamics, contrasting with the non-equilibrium, time-conditioned dynamics of traditional diffusion and flow-based models. By discarding time conditioning in favor of an implicit energy landscape, EqM enables flexible optimization-based sampling, adaptive compute, and blind partial denoising. However, standard EqM still requires 50–250 gradient steps (NFEs) for high-quality generation, and prior empirical attempts to accelerate it — via smooth gradient schedules or Hutchinson-JVP second-order Hessian penalties — exhibit either limited speedups or training instability.

In this work, we establish a self-contained mathematical theory diagnosing EqM's sampling bottlenecks and introduce **Semigroup Finite-Time Equilibrium Matching (SF-EqM)**. First, we prove that standard EqM exhibits a non-zero curl obstruction proportional to posterior noise-level uncertainty, diverging normal–tangent stiffness $\kappa(\gamma)=\Theta((1-\gamma)^{-1})$ that imposes an $\Omega(\frac{1}{\varepsilon}\ln\frac{1}{\varepsilon})$ NFE lower bound on gradient descent, and asymptotic exponential trapping ($\rho(s)\sim e^{-\lambda s}$) that precludes finite-time convergence to the data manifold $\mathcal{M}$. Second, we prove that power-law schedules $c_p(\gamma)=\frac{1}{1-p}(1-\gamma)^p$ ($p\in(0,1)$) achieve *exact finite-time manifold absorption* for any codimension $m\ge 2$, and show via variational calculus that $c^*(\gamma)=2\sqrt{1-\gamma}$ ($p=\frac{1}{2}$) is the unique minimax-optimal *Equilibrium Brachistochrone* schedule minimizing peak local truncation curvature ($\sup\lvert c c'\rvert=2$, unit arrival time $T^*=1$). Third, we introduce the autonomous horizon-renormalized field $F^*(u,h)=(u-\Phi_h(u))/h$ (conditioned solely on step horizon $h\in[0,1]$, never on noise level $\gamma$), proving that it regularizes the $p=\frac{1}{2}$ boundary cusp into a $C^1$ Lipschitz field ($\lVert D_{u_\perp}F^*\rVert_{\mathrm{op}}\le 1/h$), generalizes second-order Hessian matching to all orders in $h$, preserves all equilibrium fixed points, and acts as a universal blind 1-step manifold projector. Fourth, we prove a *Stiffness Contraction Dichotomy*: differential JVP semi-gradient training is spectrally unstable near stiff manifolds ($\lvert\lambda_\perp h\rvert\to\infty$), whereas our JVP-free Finite-Step Renormalization Semigroup operator $\mathcal{T}_{\mathrm{RG}}$ is *unconditionally contractive* ($\in[0,1)$) for arbitrary stiffness.

Together with a telescoping Wasserstein-2 convergence guarantee, we validate all theorems numerically to $10^{-16}$, on three high-dimensional manifolds ($\mathbb{R}^{32},\mathbb{R}^{64}$), and on GPU image benchmarks (MNIST and CIFAR-10, Inception-v3 FID), demonstrating 4×–32× NFE reductions at 1–4 NFEs and 4×–5× FID improvements on blind partial denoising.

## Quick Start

### Prerequisites

- Python 3.9 or higher
- [uv](https://github.com/astral-sh/uv)
- Git

### Installation

1. Clone the repository
   ```bash
   git clone https://github.com/intsystems/Minashkin-MS-Thesis.git
   cd Minashkin-MS-Thesis
   ```

2. Install uv
   ```bash
   # On macOS/Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

3. Set up the project
   ```bash
   # Create virtual environment and install dependencies
   uv venv
   source .venv/bin/activate

   # Install all project dependencies
   uv sync

   # Alternative: Use uv run to execute commands directly
   uv run python code/main.py
   ```

4. Verify installation
   ```bash
   uv run python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
   uv run python -c "import transformers; print(f'Transformers version: {transformers.__version__}')"
   ```

## Project Structure

```bash
Minashkin-MS-Thesis/
├── code/
│   ├── .venv/
│   ├── data/
│   ├── results/
│   ├── main.ipynb
│   ├── main.py
│   ├── pyproject.toml
│   └── uv.lock
├── doc/
├── figures/
├── paper/
├── slides/
├── src/
└── tests/
```


## Usage Examples

## Working with Python Files

```bash
uv run python code/main.py
```

### Working with Jupyter Notebooks
```bash
# Start Jupyter Lab with project environment
uv run jupyter lab

# Navigate to code/ and run main.ipynb
```

## Citation

If you use this research in your work, please cite:

```bibtex
@software{extending_eqm_2025,
  title={Extending Equilibrium Matching},
  authors={Minashkin, Vladislav and Grabovoy, Andrey},
  year={2025},
  url={https://github.com/intsystems/Minashkin-MS-Thesis}
}
```
