import torch
import torch.optim as optim
import numpy as np

from model import BlackScholesPINN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

K     = 100.0   # Strike Price
T     = 1.0     # Time to Maturity (1 year)
r     = 0.05    # Risk-free interest rate (5%)
sigma = 0.20    # Volatility (20%)

S_max = 200.0

# Loss weights
lambda_pde = 2.0
lambda_bc  = 1.0
lambda_ic  = 5.0

# Sampling counts
N_pde = 10000
N_bc  = 2000
N_ic  = 2000


def generate_training_data():
    """
    Generates fresh random collocation points each call.
    Called every epoch so the network generalizes across
    the full domain rather than memorizing fixed points.
    """
    # --- Interior points (PDE residual) ---
    S_pde = (torch.rand(N_pde, 1) * S_max).to(device).requires_grad_(True)
    t_pde = (torch.rand(N_pde, 1) * T).to(device).requires_grad_(True)

    # --- Terminal condition points (at expiry: t = T) ---
    S_ic = (torch.rand(N_ic, 1) * S_max).to(device)
    t_ic = (torch.ones(N_ic, 1) * T).to(device)

    # --- Boundary condition points ---
    # Half at S=0, half at S=S_max, t random across [0, T]
    t_bc_half = torch.rand(N_bc // 2, 1) * T
    S_bc = torch.cat([
        torch.zeros(N_bc // 2, 1),
        torch.ones(N_bc // 2, 1) * S_max
    ], dim=0).to(device)
    t_bc = torch.cat([t_bc_half, t_bc_half], dim=0).to(device)

    return S_pde, t_pde, S_ic, t_ic, S_bc, t_bc


# ==========================================
# 3. Loss Computation (shared by both phases)
# ==========================================
def compute_loss(model, S_pde, t_pde, S_ic, t_ic, S_bc, t_bc):
    # --- A. PDE Residual Loss ---
    V_pde   = model(S_pde, t_pde)
    dV_dS   = torch.autograd.grad(V_pde,  S_pde, grad_outputs=torch.ones_like(V_pde),  create_graph=True)[0]
    dV_dt   = torch.autograd.grad(V_pde,  t_pde, grad_outputs=torch.ones_like(V_pde),  create_graph=True)[0]
    d2V_dS2 = torch.autograd.grad(dV_dS,  S_pde, grad_outputs=torch.ones_like(dV_dS),  create_graph=True)[0]

    pde_residual = dV_dt + 0.5 * sigma**2 * S_pde**2 * d2V_dS2 + r * S_pde * dV_dS - r * V_pde
    loss_pde = torch.mean(pde_residual**2)

    # --- B. Terminal Condition Loss (payoff at expiry) ---
    V_ic      = model(S_ic, t_ic)
    V_ic_true = torch.clamp(S_ic - K, min=0.0)
    loss_ic   = torch.mean((V_ic - V_ic_true)**2)

    # --- C. Boundary Condition Loss ---
    V_bc      = model(S_bc, t_bc)
    V_bc_true = torch.zeros_like(V_bc)
    N_half    = N_bc // 2

    # S=0 boundary: option worth 0
    V_bc_true[:N_half] = 0.0
    # S=S_max boundary: deep in-the-money approximation
    t_bc_max  = t_bc[N_half:]
    V_bc_true[N_half:] = S_max - K * torch.exp(-r * (T - t_bc_max))

    loss_bc = torch.mean((V_bc - V_bc_true)**2)

    total = lambda_pde * loss_pde + lambda_ic * loss_ic + lambda_bc * loss_bc
    return total, loss_pde.item(), loss_ic.item(), loss_bc.item()


# ==========================================
# 4. Model Initialization
# ==========================================
model = BlackScholesPINN().to(device)

# Loss history for plotting later
history = {'total': [], 'pde': [], 'ic': [], 'bc': []}


# ==========================================
# 5. Phase 1 — Adam Warmup
# ==========================================
# FIX 2: Adam first to get into a smooth basin before L-BFGS.
# L-BFGS from random init is unstable — this is standard PINN practice.
ADAM_EPOCHS = 5000
adam = optim.Adam(model.parameters(), lr=1e-3)

print("=" * 55)
print(f"Phase 1: Adam warmup for {ADAM_EPOCHS} epochs")
print("=" * 55)

for epoch in range(ADAM_EPOCHS):
    # FIX 3: Resample every epoch for better generalization
    S_pde, t_pde, S_ic, t_ic, S_bc, t_bc = generate_training_data()

    adam.zero_grad()
    total, l_pde, l_ic, l_bc = compute_loss(model, S_pde, t_pde, S_ic, t_ic, S_bc, t_bc)
    total.backward()
    adam.step()

    history['total'].append(total.item())
    history['pde'].append(l_pde)
    history['ic'].append(l_ic)
    history['bc'].append(l_bc)

    if epoch % 300 == 0:
        print(f"  Epoch {epoch:04d} | Total: {total.item():.5f} | "
              f"PDE: {l_pde:.5f} | IC: {l_ic:.5f} | BC: {l_bc:.5f}")

print("Adam warmup complete.\n")


# ==========================================
# 6. Phase 2 — L-BFGS Fine-tuning
# ==========================================
# Generate one fixed batch for L-BFGS closure
# (L-BFGS requires calling closure multiple times per step
#  so points must stay fixed within each optimizer.step())
S_pde, t_pde, S_ic, t_ic, S_bc, t_bc = generate_training_data()

lbfgs = optim.LBFGS(
    model.parameters(),
    lr=0.1,
    max_iter=20,
    history_size=50,
    line_search_fn="strong_wolfe"
)

loss_metrics = {'pde': 0.0, 'ic': 0.0, 'bc': 0.0}

def closure():
    lbfgs.zero_grad()
    total, l_pde, l_ic, l_bc = compute_loss(model, S_pde, t_pde, S_ic, t_ic, S_bc, t_bc)
    loss_metrics['pde'] = l_pde
    loss_metrics['ic']  = l_ic
    loss_metrics['bc']  = l_bc
    total.backward()
    return total

LBFGS_EPOCHS = 200
print("=" * 55)
print(f"Phase 2: L-BFGS fine-tuning for {LBFGS_EPOCHS} epochs")
print("=" * 55)

for epoch in range(LBFGS_EPOCHS):
    loss = lbfgs.step(closure)

    history['total'].append(loss.item())
    history['pde'].append(loss_metrics['pde'])
    history['ic'].append(loss_metrics['ic'])
    history['bc'].append(loss_metrics['bc'])

    if epoch % 20 == 0:
        print(f"  Epoch {epoch:03d} | Total: {loss.item():.5f} | "
              f"PDE: {loss_metrics['pde']:.5f} | "
              f"IC: {loss_metrics['ic']:.5f} | "
              f"BC: {loss_metrics['bc']:.5f}")

print("L-BFGS fine-tuning complete.\n")


# ==========================================
# 7. Save Model + Loss History
# ==========================================
torch.save(model.state_dict(), "pinn_blackscholes.pth")
np.save("loss_history.npy", history)

print("Model saved  →  pinn_blackscholes.pth")
print("Loss history →  loss_history.npy")
print("Run validate.py next to generate plots.")