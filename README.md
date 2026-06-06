# Physics-Informed Neural Networks (PINN) for Black-Scholes Option Pricing

[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu121-ee4c2c)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An elegant, data-free deep learning engine that solves the continuous-time **Black-Scholes Partial Differential Equation (PDE)** for European Call Options using PyTorch. 

Instead of training on historical or simulated market option price data, this model embeds the underlying stochastic calculus laws directly into the neural network's loss function via automatic differentiation (Autograd).

---

## 📊 Performance & Validation Summary

The trained model was validated against the exact analytical closed-form Black-Scholes formula across a dense grid of 10,000 distinct space-time coordinates ($S \in [0, 200]$, $t \in [0, 1]$).

* **Global Mean Absolute Error (MAE):** `$0.0384` (3.8 cents average error across the entire domain)
* **Mean Relative Error (%):** `0.25%` (Evaluated where $V(S,t) > \$1.00$)
* **Max Absolute Error:** `$1.1904` (Isolated at the non-differentiable strike boundary at expiration)
* **In-The-Money MAE ($S > 100$):** `$0.0181` (1.8 cents error)

---

## 🧠 Core Methodology & Architecture

### 1. The Financial Governing Law
Any valid derivative pricing function $V(S,t)$ must strictly satisfy the Black-Scholes PDE:

$$\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + rS \frac{\partial V}{\partial S} - rV = 0$$

Where the fixed contract parameters are configured as:
* **Strike Price ($K$):** $100.0$
* **Maturity ($T$):** $1.0$ Year
* **Risk-Free Interest Rate ($r$):** $5\%$ ($0.05$)
* **Volatility ($\sigma$):** $20\%$ ($0.20$)

### 2. Deep Optimization Pipeline
* **Architecture:** 4-layer Multi-Layer Perceptron (MLP) with $64$ hidden units per layer. 
* **Activation:** Smooth hyperbolic tangent (`Tanh`) functions are utilized to ensure stable, non-zero second-order derivatives ($\frac{\partial^2 V}{\partial S^2}$).
* **Loss Weighting (Hyperparameter Tuning):** To combat gradient pathologies, loss components are explicitly weighted as $\lambda_{pde} = 2.0$, $\lambda_{bc} = 1.0$, and $\lambda_{ic} = 5.0$, hard-anchoring the model to its boundary rules.
* **Two-Phase Optimization Scheduling:**
  1. **Phase 1 (Adam Warmup):** 3,000 epochs using the Adam optimizer ($lr=10^{-3}$) with dynamic spatial resampling to escape random weight initialization noise and enter a stable local basin.
  2. **Phase 2 (L-BFGS Fine-Tuning):** 200 epochs using a second-order quasi-Newton optimizer with `strong_wolfe` line searches to calculate exact surface curvature and accelerate convergence.

---

## 📈 Visualizations (Generated Portfolio Artifacts)

### 1. Loss Convergence Profile
The hand-off from the first-order Adam optimizer to the second-order L-BFGS engine shows an immediate, steep decline in physics and terminal residuals into highly stable tracking regions.
![Loss Convergence](plots/loss_convergence.png)

### 2. Pricing Surface & Error Heatmaps
The PINN-learned surface tracks the exact analytical ground truth perfectly, maintaining sub-penny variations across almost all active trading zones.
![Pricing Surface Comparison](plots/pricing_surface_comparison.png)
![Error Heatmap](plots/error_heatmap.png)

### 3. Automated Greeks Extraction (Risk Management Suite)
By enabling gradient tracking on input spaces, the network outputs the exact partial derivatives of the pricing surface via backpropagation paths—**completely free of extra training cycles**.

* **Delta ($\Delta = \frac{\partial V}{\partial S}$):** Represents the replication hedge weight. Tracks the analytical normal CDF curve perfectly, scaling smoothly from 0 (out-of-the-money) to 1.0 (deeply in-the-money).
![Option Delta](plots/greek_delta.png)

* **Gamma ($\Gamma = \frac{\partial^2 V}{\partial S^2}$):** Measures the acceleration of Delta (hedge stability). The network successfully maps a smooth, continuous second-order bell curve centered directly over the strike price ($K=100$), proving the efficacy of `Tanh` activations.
![Option Gamma](plots/greek_gamma.png)

* **Theta ($\Theta = \frac{\partial V}{\partial t}$):** Captures daily time decay. It reveals a violent negative decay profile spiking right at the strike price at mid-lifetime ($t=0.5$), matching continuous-time financial theory.
![Option Theta](plots/greek_theta.png)

---

## 🛠️ Project Workspace & Setup

### Folder Layout
```text
_PINN/
│
├── plots/                # Auto-generated visualization files
├── analytical_bs.py      # Closed-form mathematical solution baseline
├── model.py              # PyTorch MLP Deep Neural Network architecture
├── train.py              # Dual-phase Adam + L-BFGS training loop script
├── visualize.py          # Validation engine, metric generator, and plotting layers
└── main.py               # Central orchestrator execution pipeline