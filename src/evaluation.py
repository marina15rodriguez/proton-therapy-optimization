"""Plan evaluation: DVH, dose statistics, TCP and NTCP models."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm


def compute_dvh(d_r, num_bins=100, dmax=None):
    """Compute cumulative dose-volume histogram for a region.

    Returns (bin_centers, dvh_percent).
    """
    dmax = dmax if dmax is not None else d_r.max()
    hist, bin_edges = np.histogram(d_r, bins=num_bins, range=(0, dmax))
    dvh = 100.0 * np.flip(np.cumsum(np.flip(hist))) / len(d_r)
    return bin_edges[:-1], dvh


def compute_dx(doses, x_percent):
    """Return the dose received by at least x% of the volume (Dx)."""
    return np.percentile(doses, 100 - x_percent)


def plot_dvh(dose, masks, regions, title, output_path, linestyle="-"):
    """Compute and plot DVH curves for a set of regions."""
    dmax = dose.max()
    plt.figure(figsize=(10, 6))
    for region in regions:
        mask = masks[region].astype(bool)
        bins, dvh = compute_dvh(dose[mask], dmax=dmax)
        plt.plot(bins, dvh, label=region, linestyle=linestyle)
    plt.xlabel("Dose [Gy]")
    plt.ylabel("Volume ≥ Dose [%]")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"DVH saved to {output_path}")


def plot_dvh_comparison(dose_0, dose_50, masks, regions, output_path):
    """Overlay DVH curves for two respiratory phases (0% and 50%)."""
    dmax = max(dose_0.max(), dose_50.max())
    plt.figure(figsize=(10, 6))
    for region in regions:
        mask = masks[region].astype(bool)
        bins_0, dvh_0 = compute_dvh(dose_0[mask], dmax=dmax)
        bins_50, dvh_50 = compute_dvh(dose_50[mask], dmax=dmax)
        plt.plot(bins_0, dvh_0, label=f"{region} (0%)", linestyle="-")
        plt.plot(bins_50, dvh_50, label=f"{region} (50%)", linestyle="--")
    plt.xlabel("Dose [Gy]")
    plt.ylabel("Volume ≥ Dose [%]")
    plt.title("DVH Overlay: 0% vs 50% Breathing Phase")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"DVH comparison saved to {output_path}")


def print_dose_statistics(dose, masks, regions):
    """Print D98, D2, and mean dose for each region."""
    print(f"\n{'Region':<15} {'D98':>6} {'D2':>6} {'D98-D2':>8} {'Mean':>7}")
    print("-" * 50)
    for region in regions:
        doses = dose[masks[region].astype(bool)]
        D98 = compute_dx(doses, 98)
        D2 = compute_dx(doses, 2)
        print(f"{region:<15} {D98:6.2f} {D2:6.2f} {D98 - D2:8.2f} {doses.mean():7.2f}")


# ---------------------------------------------------------------------------
# TCP models
# ---------------------------------------------------------------------------

def poisson_tcp(dose, alpha, beta, N0):
    """Poisson TCP model using linear-quadratic cell survival."""
    SF = np.exp(-alpha * dose - beta * dose ** 2)
    return np.exp(-N0 * SF)


def logistic_tcp(dose, D50, k):
    """Logistic TCP model."""
    return 1 / (1 + np.exp(k * (D50 - dose)))


def plot_tcp(dose_0, dose_50, masks, output_path,
             alpha=0.3, beta=0.03, N0=1e6, D50=50, k=0.2):
    """Plot TCP curves and mark operating points for both phases."""
    target_mask = masks["CTV"].astype(bool)
    mean_dose_0 = dose_0[target_mask].mean()
    mean_dose_50 = dose_50[target_mask].mean()

    doses = np.linspace(0, 80, 500)
    tcp_poisson = poisson_tcp(doses, alpha, beta, N0)
    tcp_logistic = logistic_tcp(doses, D50, k)

    plt.figure(figsize=(10, 6))
    plt.plot(doses, tcp_poisson, "--", label="Poisson TCP")
    plt.plot(doses, tcp_logistic, "-", label="Logistic TCP")
    for phase, mean_dose, color in [("0%", mean_dose_0, "blue"), ("50%", mean_dose_50, "red")]:
        plt.axvline(mean_dose, color=color, linestyle="--", label=f"Phase {phase}: {mean_dose:.1f} Gy")
        plt.scatter(mean_dose, poisson_tcp(mean_dose, alpha, beta, N0), color=color, marker="o")
        plt.scatter(mean_dose, logistic_tcp(mean_dose, D50, k), color=color, marker="s")
    plt.xlabel("Dose [Gy]")
    plt.ylabel("TCP")
    plt.title("TCP vs. Dose for 0% and 50% Breathing Phases")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"TCP plot saved to {output_path}")


# ---------------------------------------------------------------------------
# NTCP models
# ---------------------------------------------------------------------------

def lkb_ntcp(dose, td50, m):
    """Lyman-Kutcher-Burman NTCP model (parallel organs)."""
    t = (dose - td50) / (m * td50)
    return norm.cdf(t)


def poisson_ntcp(dose, d50, gamma):
    """Poisson NTCP model (serial organs)."""
    return 1 / (1 + (d50 / dose) ** (4 * gamma))


def print_ntcp(organs):
    """Compute and print NTCP for a dict of organ parameters.

    organs: {name: ('serial', dose, d50, gamma) or ('parallel', dose, td50, m)}
    """
    print(f"\n{'Organ':<15} {'NTCP':>8}")
    print("-" * 25)
    for organ, values in organs.items():
        organ_type, dose = values[0], values[1]
        if organ_type == "serial":
            ntcp = poisson_ntcp(dose, d50=values[2], gamma=values[3])
        else:
            ntcp = lkb_ntcp(dose, td50=values[2], m=values[3])
        print(f"{organ:<15} {ntcp:8.3f}")
