import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from model import BlackScholesPINN
from analytical_bs import black_scholes_call

# Setup Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Re-use your exact hyperparameters
K = 100.0
T = 1.0
r = 0.05
sigma = 0.20
S_max = 200.0  

# Ensure the 'plots' folder exists safely
output_dir = "plots"
os.makedirs(output_dir, exist_ok=True)

# ==========================================
# 1. Plot Loss Convergence Curves
# ==========================================
def plot_loss_history():
    # Load the history dictionary (allow_pickle is required for object arrays)
    history = np.load("loss_history.npy", allow_pickle=True).item()
    
    plt.figure(figsize=(10, 5))
    plt.plot(history['total'], label='Total Loss', color='black', alpha=0.7)
    plt.plot(history['pde'], label='PDE Residual Loss', linestyle='--')
    plt.plot(history['ic'], label='Terminal Loss (IC)', linestyle=':')
    plt.plot(history['bc'], label='Boundary Loss (BC)', linestyle='-.')
    
    # Mark where L-BFGS took over
    plt.axvline(x=3000, color='red', linestyle='-', label='L-BFGS Hand-off')
    
    plt.yscale('log')
    plt.title('PINN Convergence Profile (Log Scale)')
    plt.xlabel('Optimization Epochs')
    plt.ylabel('Loss Value')
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    
    # Save directly inside the plots folder
    plt.savefig(os.path.join(output_dir, 'loss_convergence.png'), dpi=300)
    print("✓ Saved plots/loss_convergence.png")
    plt.close()

# ==========================================
# 2. Plot 3D Price Surface Comparison & Metrics
# ==========================================
def generate_plots():
    # Load trained model weights
    model = BlackScholesPINN().to(device)
    model.load_state_dict(torch.load("pinn_blackscholes.pth", map_location=device))
    model.eval()
    
    # Create evaluation dense grid
    S_space = np.linspace(0, S_max, 100)
    t_space = np.linspace(0, T, 100)
    S_grid, t_grid = np.meshgrid(S_space, t_space)
    
    # Convert grid matrices to flat column vectors for PyTorch processing
    S_flat = S_grid.flatten().reshape(-1, 1)
    t_flat = t_grid.flatten().reshape(-1, 1)
    
    S_tensor = torch.tensor(S_flat, dtype=torch.float32).to(device)
    t_tensor = torch.tensor(t_flat, dtype=torch.float32).to(device)
    
    # Enable gradient tracking on validation points to automatically extract Greeks
    S_tensor.requires_grad_(True)
    t_tensor.requires_grad_(True)
    
    # Forward Pass through PINN
    V_pred_tensor = model(S_tensor, t_tensor)
    
    # Extract Greeks via Autograd for Phase 5 proof
    dV_dS = torch.autograd.grad(V_pred_tensor, S_tensor, grad_outputs=torch.ones_like(V_pred_tensor), create_graph=True)[0]
    d2V_dS2 = torch.autograd.grad(dV_dS, S_tensor, grad_outputs=torch.ones_like(dV_dS))[0]
    
    # Detach and shape back to grids
    V_pinn = V_pred_tensor.detach().cpu().numpy().reshape(100, 100)
    delta_pinn = dV_dS.detach().cpu().numpy().reshape(100, 100)
    gamma_pinn = d2V_dS2.detach().cpu().numpy().reshape(100, 100)
    
    # Calculate exact Ground Truth
    V_exact = black_scholes_call(S_grid, t_grid, K, T, r, sigma)
    
    # ==========================================
    # NEW: Quant Performance Metric Calculations
    # ==========================================
    error_abs = np.abs(V_pinn - V_exact)
    global_mae = np.mean(error_abs)
    
    # Relative error only where option has real value (> $1)
    # Excluding near-zero price regions where division explodes meaninglessly
    mask = V_exact > 1.0
    relative_error_pct = np.mean(error_abs[mask] / V_exact[mask]) * 100
    coverage = np.sum(mask) / mask.size * 100

    print("\n" + "="*50)
    print("   PINN VALIDATION METRICS OVER FULL DOMAIN  ")
    print("="*50)
    print(f"  Global MAE (all points)  : ${global_mae:.4f}")
    print(f"  Mean Relative Error      : {relative_error_pct:.2f}%")
    print(f"  (computed where V > $1 — {coverage:.0f}% of domain)")
    print(f"  Max Absolute Error       : ${np.max(error_abs):.4f}")
    print(f"  MAE in-the-money (S>100) : ${np.mean(error_abs[:, S_space > 100]):.4f}")
    print("="*50 + "\n")
    
    # --- Plotting the 3D Pricing Surface ---
    fig = plt.figure(figsize=(14, 6))
    
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.plot_surface(S_grid, t_grid, V_pinn, cmap='viridis', edgecolor='none')
    ax1.set_title('PINN Learned Pricing Surface $V(S,t)$')
    ax1.set_xlabel('Stock Price S')
    ax1.set_ylabel('Time t')
    
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.plot_surface(S_grid, t_grid, V_exact, cmap='plasma', edgecolor='none')
    ax2.set_title('Analytical Ground Truth Surface')
    ax2.set_xlabel('Stock Price S')
    ax2.set_ylabel('Time t')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'pricing_surface_comparison.png'), dpi=300)
    print("✓ Saved plots/pricing_surface_comparison.png")
    plt.close()

    # --- Plotting Error Heatmap ---
    plt.figure(figsize=(8, 6))
    plt.contourf(S_grid, t_grid, error_abs, levels=50, cmap='Reds')
    plt.colorbar(label='Absolute Valuation Error ($)')
    plt.title('Absolute Error Heatmap Across Domain Space')
    plt.xlabel('Stock Price S')
    plt.ylabel('Time t')
    plt.savefig(os.path.join(output_dir, 'error_heatmap.png'), dpi=300)
    print("✓ Saved plots/error_heatmap.png")
    plt.close()
    
    # --- Plotting Delta: PINN vs Analytical at t=0 ---
    # Analytical Delta at t=0 (one full year to expiry)
    from scipy.stats import norm as scipy_norm
    tau_t0 = T  # t=0 means tau = T - 0 = T
    d1_analytical = (np.log(S_space / K) + (r + 0.5 * sigma**2) * tau_t0) / (sigma * np.sqrt(tau_t0))
    delta_analytical_t0 = scipy_norm.cdf(d1_analytical)

    plt.figure(figsize=(8, 5))
    plt.plot(S_space, delta_pinn[0, :],    label='PINN Delta (t=0)',       color='blue',  linewidth=2)
    plt.plot(S_space, delta_analytical_t0, label='Analytical Delta (t=0)', color='red',   linestyle='--', linewidth=2)
    plt.axvline(x=K, color='black', alpha=0.4, label=f'Strike K={K:.0f}')
    plt.ylim(-0.05, 1.10)  # enforce valid Delta range for readability
    plt.title('Option Delta $\\partial V / \\partial S$ — PINN vs Analytical')
    plt.xlabel('Stock Price S')
    plt.ylabel('Delta  (∂V/∂S)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'greek_delta.png'), dpi=300)
    print("✓ Saved plots/greek_delta.png")
    plt.close()

if __name__ == "__main__":
    plot_loss_history()
    generate_plots()