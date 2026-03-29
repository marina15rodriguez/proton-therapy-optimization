"""Main script: full proton therapy treatment planning pipeline."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from optimization import adaptive_weight_adjustment, compute_total_cost_and_gradient, gradient_descent
from evaluation import (
    plot_dvh, plot_dvh_comparison, plot_tcp,
    print_dose_statistics, print_ntcp,
)

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
print("Loading data...")
ct_phase_0 = np.load(DATA_DIR / "CT_phase_0.npy", allow_pickle=True)
ct_phase_5 = np.load(DATA_DIR / "CT_phase_5.npy", allow_pickle=True)

B0 = np.load(DATA_DIR / "Beamlets_phase_0.npy", allow_pickle=True)
B50 = np.load(DATA_DIR / "Beamlets_phase_5.npy", allow_pickle=True)

B0 = B0.T if B0.shape[0] < B0.shape[1] else B0
B50 = B50.T if B50.shape[0] < B50.shape[1] else B50
print(f"Beamlet matrix (0%):  {B0.shape}")
print(f"Beamlet matrix (50%): {B50.shape}")

rt0 = np.load(DATA_DIR / "RTSTRUCT_dict_phase_0.npz", allow_pickle=True)
rt5 = np.load(DATA_DIR / "RTSTRUCT_dict_phase_5.npz", allow_pickle=True)

masks = {k: rt0[k].flatten().astype(bool) for k in rt0.files}
masks["CTV_max"] = masks["CTV"].copy()
masks["CTV_min"] = masks["CTV"].copy()

# Exclude other organs from body mask
other_keys = [k for k in masks if k not in ("Body", "CTV_max", "CTV_min")]
union_others = np.zeros_like(masks["Body"])
for organ in other_keys:
    union_others |= masks[organ]
masks["Body"] &= ~union_others

# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------
constraints = {
    "CTV_max":     ("max",      60.0,  4.7),
    "CTV_min":     ("min",      50.4, 64.1),
    "Heart":       ("mean_max", 26.0,  0.2),
    "Lungs":       ("mean_max",  7.0,  0.2),
    "Liver":       ("mean_max", 32.0,  0.2),
    "Spinal canal":("max",      20.0,  9.4),
    "Body":        ("body_max", 10.0,  0.2),
}

# ---------------------------------------------------------------------------
# Step size comparison
# ---------------------------------------------------------------------------
print("\n=== Step size comparison ===")
u0 = np.ones(B0.shape[1])
step_sizes = [1e-2, 5e-2, 1e-3, 5e-3, 1e-4, 5e-4]
cost_traces = {}
for lr in step_sizes:
    print(f"\nStep size = {lr}")
    costs, _ = gradient_descent(u0, B0, masks, constraints, lr=lr, iters=150)
    cost_traces[lr] = costs

import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
for lr, costs in cost_traces.items():
    plt.plot(costs, label=str(lr))
plt.xlabel("Iteration")
plt.ylabel("Cost")
plt.title("Convergence for various step sizes")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "step_size_comparison.png")
plt.close()
print(f"Step size comparison saved to {RESULTS_DIR / 'step_size_comparison.png'}")

# ---------------------------------------------------------------------------
# Adaptive weight optimization (0% phase)
# ---------------------------------------------------------------------------
print("\n=== Adaptive weight optimization (0% phase) ===")
u_opt, final_constraints, _ = adaptive_weight_adjustment(
    u0, B0, masks, constraints, lr=5e-3, inner_iters=80, max_iters=3
)

dose_0 = B0 @ (u_opt ** 2)
regions = ["CTV", "Heart", "Lungs", "Liver", "Spinal canal"]

plot_dvh(dose_0, masks, regions, "DVH — 0% Phase (optimized)", RESULTS_DIR / "dvh_phase0.png")
print_dose_statistics(dose_0, masks, regions)

# ---------------------------------------------------------------------------
# 50% phase optimization
# ---------------------------------------------------------------------------
print("\n=== Optimization (50% phase) ===")
masks_50 = {k: rt5[k].flatten().astype(bool) for k in rt5.files}
masks_50["CTV_max"] = masks_50["CTV"].copy()
masks_50["CTV_min"] = masks_50["CTV"].copy()

u0_50 = np.ones(B50.shape[1])
costs_50, u_opt_50 = gradient_descent(u0_50, B50, masks_50, final_constraints, lr=5e-3, iters=150)
dose_50 = B50 @ u_opt_50

plot_dvh(dose_50, masks_50, regions, "DVH — 50% Phase", RESULTS_DIR / "dvh_phase50.png")
plot_dvh_comparison(dose_0, dose_50, masks, regions, RESULTS_DIR / "dvh_comparison.png")

# ---------------------------------------------------------------------------
# TCP
# ---------------------------------------------------------------------------
print("\n=== TCP ===")
plot_tcp(dose_0, dose_50, masks, RESULTS_DIR / "tcp.png")

# ---------------------------------------------------------------------------
# NTCP
# ---------------------------------------------------------------------------
print("\n=== NTCP ===")
ntcp_organs = {
    "Heart":        ("serial",   45, 50, 2.0),
    "Spinal Canal": ("serial",   40, 45, 1.5),
    "Lungs":        ("parallel", 20, 30, 0.25),
    "Liver":        ("parallel", 35, 40, 0.15),
}
print_ntcp(ntcp_organs)

print("\nDone. All results saved to results/")
