"""
Raw-signal PEA field-percentage-change method.
Self-contained demo. Implements, in code, the strategies in the
Seri / Hozumi / Mazzanti exchanges:

   steps 1-4: DC removal, cumulative integral, per-bin dC%,
   capacitive anchor E(t0,r) = V / ln(r_o/r_i) / r
   exclusion zone from a denominator threshold AND the measured
   electrode-peak width (not a hardcoded window)
   baseline estimated from a signal-free region (post-GND tail),
   not the whole-trace mean
   E_bias(r) quadratic regularization as an alternative to masking
   (both shown side by side)
   space-charge density by differentiating the reconstructed field
"""

import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# Geometry (coaxial mini-cable)
# ----------------------------------------------------------------------
r_i, r_o = 2.0e-3, 4.0e-3        # inner / outer insulation radius [m]
V = 20e3                         # applied DC voltage [V]
v_s = 2000.0                     # sound velocity [m/s] (constant here)
eps = 12.0 * 8.854e-12           # permittivity [F/m] (relative eps_r = 12)

# Transit time across the insulation (r_o - r_i) / v_s = 1.0 us, so the GND
# electrode peak lands at tau = 1.0 us and the dielectric spans tau in [0, 1.0] us.
tau_axis_max = 1.5e-6            # scope window, with a quiet tail after the GND peak

# ----------------------------------------------------------------------
# Time axis (oscilloscope) and depth map (step 2)
# ----------------------------------------------------------------------
N = 1024
tau = np.linspace(0, tau_axis_max, N)   # acoustic time-of-flight [s]
r = r_i + v_s * tau                     # depth [m]; cancels in the ratio

# ----------------------------------------------------------------------
# Synthetic raw signals v(t, tau)
# Two opposite-sign electrode peaks (HV +, GND -) bound a growing bulk
# space-charge feature. A small instrumental DC offset is added so that the
# baseline estimator has something to remove.
# ----------------------------------------------------------------------
def gauss(center, width, amp):
    return amp * np.exp(-0.5 * ((tau - center) / width) ** 2)

baseline_true = 0.03                      # instrumental DC offset
sigma_peak = 0.08e-6                      # electrode peak width [s] (Gaussian sigma)
tau_hv, tau_gnd = 0.10e-6, 1.0e-6         # electrode peak centres [s]

electrode_hv  = gauss(tau_hv,  sigma_peak, +1.0)
electrode_gnd = gauss(tau_gnd, sigma_peak, -1.0)
bulk_t0 = gauss(0.55e-6, 0.25e-6, +0.15)  # bulk space charge at t0
bulk_t  = gauss(0.55e-6, 0.25e-6, +0.45)  # bulk space charge grows

v_t0_raw = baseline_true + electrode_hv + electrode_gnd + bulk_t0
v_t_raw  = baseline_true + electrode_hv + electrode_gnd + bulk_t

# ----------------------------------------------------------------------
# Step 3a: baseline from a signal-free region (Hozumi)
# In PEA the HV peak sits at the very front, so there is no quiet region
# before it; the baseline is estimated from the post-GND tail. A whole-trace
# mean would remove real signal because the two electrode peaks have unequal
# areas in cylindrical geometry.
# ----------------------------------------------------------------------
def estimate_baseline(v, tau):
    quiet = tau > tau_gnd + 3 * sigma_peak      # flat tail after the GND peak
    return np.mean(v[quiet])

base_t0 = estimate_baseline(v_t0_raw, tau)
base_t  = estimate_baseline(v_t_raw, tau)
v_t0 = v_t0_raw - base_t0
v_t  = v_t_raw - base_t

# ----------------------------------------------------------------------
# Step 3b: cumulative integral (simple form; the r-weighted form is only
# needed for the absolute field, not for the percentage change)
# ----------------------------------------------------------------------
def cumtrapz(y, x):
    return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])

C_t0 = cumtrapz(v_t0, tau)
C_t  = cumtrapz(v_t, tau)

# ----------------------------------------------------------------------
# Exclusion zone (Paolo): denominator threshold AND measured peak width
#   - threshold: drop bins where |C(t0)| < frac_thresh * max|C(t0)|
#   - peak width: drop bins within n_peak_sigma of either electrode centre
# The two criteria are combined; the result is the analysable bulk region.
# ----------------------------------------------------------------------
frac_thresh = 0.20                        # 20% of nominal field proxy
n_peak_sigma = 3.0                        # guard band = 3 sigma around each peak
near_peak = ((np.abs(tau - tau_hv) < n_peak_sigma * sigma_peak) |
             (np.abs(tau - tau_gnd) < n_peak_sigma * sigma_peak))
above_thresh = np.abs(C_t0) >= frac_thresh * np.max(np.abs(C_t0))
valid = above_thresh & ~near_peak         # boolean mask of usable bins

# ----------------------------------------------------------------------
# Step 4: per-bin percentage change
# ----------------------------------------------------------------------
eps_guard = 1e-9 * np.max(np.abs(C_t0))
denom = np.where(np.abs(C_t0) < eps_guard, np.sign(C_t0 + (C_t0 == 0)) * eps_guard, C_t0)
dC_pct = (C_t - C_t0) / denom * 100.0

# ----------------------------------------------------------------------
# Field reconstruction: capacitive anchor at volt-on t0 (Paolo)
# ----------------------------------------------------------------------
E_t0 = V / np.log(r_o / r_i) / r          # E(t0, r) [V/m]

# Strategy A -- masked field: NaN outside the valid bulk region
E_t_masked = E_t0 * (1.0 + dC_pct / 100.0)
E_t_masked = np.where(valid, E_t_masked, np.nan)

# Strategy B -- E_bias(r) quadratic regularization (Hozumi)
# Zero inside the dielectric (r_i <= r <= r_o); quadratic ramp outside so the
# slope is zero at the boundary (more conservative than a linear ramp).
# Expressed in the same units as C (a field proxy), scaled to max|C(t0)|.
E_bias_0 = 0.05 * np.max(np.abs(C_t0))    # bias magnitude, 5% of nominal proxy
def E_bias_quadratic(r):
    b = np.zeros_like(r)
    lo = r < r_i
    hi = r > r_o
    b[lo] = E_bias_0 * ((r[lo] - r_i) / (r_o - r_i)) ** 2
    b[hi] = E_bias_0 * ((r[hi] - r_o) / (r_o - r_i)) ** 2
    return b

E_bias_r = E_bias_quadratic(r)
# Regularized ratio: add the bias to numerator and denominator proxies so the
# ratio stays finite where C_t0 -> 0 outside the dielectric. Inside the
# dielectric the bias is zero, so guard the denominator there against inf.
den_reg = C_t0 + E_bias_r
den_reg = np.where(np.abs(den_reg) < eps_guard,
                   np.sign(den_reg + (den_reg == 0)) * eps_guard, den_reg)
E_t_reg = E_t0 * (C_t + E_bias_r) / den_reg

# ----------------------------------------------------------------------
# Space-charge density by differentiating the reconstructed field (Hozumi)
# Gauss law in cylindrical form: rho(r) = (1/r) d(r * eps * E)/dr
# ----------------------------------------------------------------------
def rho_cylindrical(E, r, eps):
    rE = r * eps * E
    d_rE = np.gradient(rE, r)
    return d_rE / r

# Differentiate the SMOOTH regularized field (no NaN jumps at the mask
# edges), then mask the result to the valid bulk region. Differentiating the
# masked field instead would put huge artificial spikes at the mask boundaries.
rho_t0 = rho_cylindrical(E_t0, r, eps)        # capacitive field -> rho = 0
rho_t  = rho_cylindrical(E_t_reg, r, eps)
rho_t  = np.where(valid, rho_t, np.nan)

# ----------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------
fig, ax = plt.subplots(2, 3, figsize=(15, 7))

# (1) raw signals + baseline + signal-free window
ax[0, 0].plot(tau * 1e6, v_t0_raw, label="v(t0) raw")
ax[0, 0].plot(tau * 1e6, v_t_raw, label="v(t) raw")
ax[0, 0].axhline(base_t0, color="tab:blue", ls=":", lw=1, label="baseline est.")
ax[0, 0].axhline(0, color="k", lw=0.5)
ax[0, 0].axvspan(tau_gnd + 3 * sigma_peak, tau_axis_max,
                 color="tab:blue", alpha=0.12, label="quiet tail")
ax[0, 0].set_xlabel("tau [us]"); ax[0, 0].set_ylabel("v [a.u.]")
ax[0, 0].set_title("1. Raw signals + baseline from quiet tail")
ax[0, 0].legend(fontsize=8)

# (2) cumulative integrals + threshold
ax[0, 1].plot(tau * 1e6, C_t0, label="C(t0)")
ax[0, 1].plot(tau * 1e6, C_t, label="C(t)")
thr = frac_thresh * np.max(np.abs(C_t0))
ax[0, 1].axhline(thr, color="r", ls="--", lw=1, label=f"±{int(frac_thresh*100)}% threshold")
ax[0, 1].axhline(-thr, color="r", ls="--", lw=1)
ax[0, 1].axhline(0, color="k", lw=0.5)
ax[0, 1].set_xlabel("tau [us]"); ax[0, 1].set_ylabel("C [a.u.]")
ax[0, 1].set_title("2. Cumulative integral + denominator threshold")
ax[0, 1].legend(fontsize=8)

# (3) dC% with exclusion zone shaded
dC_valid = np.where(valid, dC_pct, np.nan)
ax[0, 2].plot(r * 1e3, dC_valid, color="tab:green")
ax[0, 2].axhline(0, color="k", lw=0.5)
ax[0, 2].fill_between(r * 1e3, -60, 160, where=~valid,
                      color="grey", alpha=0.3, label="excluded")
ax[0, 2].set_xlabel("depth r [mm]"); ax[0, 2].set_ylabel("dC% [%]")
ax[0, 2].set_ylim(-60, 160)
ax[0, 2].set_xlim(r_i * 1e3, r_o * 1e3)   # restrict to the insulation interior
ax[0, 2].set_title("3. Per-bin % change (excluded zones shaded)")
ax[0, 2].legend(fontsize=8)

# (4) reconstructed field: masked vs regularized vs reference
ax[1, 0].plot(r * 1e3, E_t0 / 1e6, "k--", label="E(t0) capacitive")
ax[1, 0].plot(r * 1e3, E_t_masked / 1e6, "o-", ms=3, color="tab:green",
              label="E(t) masked")
ax[1, 0].plot(r * 1e3, E_t_reg / 1e6, "-", color="tab:orange",
              label="E(t) E_bias-regularized")
ax[1, 0].axvline(r_i * 1e3, color="k", lw=0.5, ls=":")
ax[1, 0].axvline(r_o * 1e3, color="k", lw=0.5, ls=":")
ax[1, 0].set_xlabel("depth r [mm]"); ax[1, 0].set_ylabel("E [MV/m]")
ax[1, 0].set_xlim(r_i * 1e3, r_o * 1e3)   # restrict to the insulation interior
ax[1, 0].set_title("4. Reconstructed field: mask vs E_bias(r)")
ax[1, 0].legend(fontsize=8)

# (5) E_bias(r) profile
ax[1, 1].plot(r * 1e3, E_bias_r / np.max(np.abs(C_t0)), color="tab:orange")
ax[1, 1].axvline(r_i * 1e3, color="k", lw=0.5, ls=":")
ax[1, 1].axvline(r_o * 1e3, color="k", lw=0.5, ls=":")
ax[1, 1].set_xlabel("depth r [mm]"); ax[1, 1].set_ylabel("E_bias / max|C(t0)|")
ax[1, 1].set_title("5. E_bias(r) quadratic ramp (0 inside dielectric)")

# (6) space-charge density from differentiating the field
ax[1, 2].plot(r * 1e3, rho_t0, "k--", label="rho(t0)")
ax[1, 2].plot(r * 1e3, rho_t, "o-", ms=3, color="tab:red", label="rho(t)")
ax[1, 2].axhline(0, color="k", lw=0.5)
ax[1, 2].set_xlabel("depth r [mm]"); ax[1, 2].set_ylabel("rho [C/m$^3$]")
ax[1, 2].set_xlim(r_i * 1e3, r_o * 1e3)   # restrict to the insulation interior
ax[1, 2].set_title("6. Charge density: rho = (1/r) d(r eps E)/dr")
ax[1, 2].legend(fontsize=8)

plt.tight_layout()
plt.savefig("media/image1.png", dpi=150)
plt.show()
print("figure written to media/image1.png")
print(f"valid bulk bins: {valid.sum()} / {N}")
print(f"baseline estimates: t0={base_t0:.4f}, t={base_t:.4f} (true={baseline_true})")
