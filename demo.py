"""Idealized cylindrical PEA demonstration with complete electrode responses.
The acquisition includes quiet regions before and after both electrodes.
The physical interior field preserves the applied voltage and uses a charge-free
reference. A smooth boundary window represents finite spatial resolution;
it is not a calibrated acoustic propagation model. The raw proxy is proportional
to (1/r) d(rE)/dr. Radius-weighted integration recovers rE up to gain and
integration constant. Relative tail checks quantify the finite-window error.
No attenuation, dispersion, noise or reflections are simulated.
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
A = V / np.log(r_o / r_i)        # capacitive field: E_cap(r) = A / r

# ----------------------------------------------------------------------
# Time axis (oscilloscope) and depth map
# Transit time across the insulation is 1 us. Pre- and post-electrode
# windows retain the complete finite-width responses.
# ----------------------------------------------------------------------
sigma_r = 0.10e-3  # response-transition width [m], defined before the grid
N = 4096
tau_axis_max = 2.0e-6
tau = np.linspace(0, tau_axis_max, N)   # acoustic time-of-flight [s]
# Start the grid a few widths BELOW r_i so that r*E ~ 0 at the first sample.
# Then the cumulative integral of r*v starts at 0 and, because E = 0 outside
# the insulation, returns to 0 on the right as well.
r_start = r_i - 10 * sigma_r
r = r_start + v_s * tau                 # depth [m]
dr = r[1] - r[0]                        # uniform depth step [m]
dielectric = (r >= r_i) & (r <= r_o)

# ----------------------------------------------------------------------
# Forward model: build the raw signal from a real field E(r)
# ----------------------------------------------------------------------

r_m, w_m = 3.0e-3, 0.5e-3        # bulk charge bump centre / width [m]

def bump(r_):
    return np.exp(-0.5 * ((r_ - r_m) / w_m) ** 2)

def window(r_):
    """Smooth 1 inside the insulation, 0 outside, tapering over ~sigma_r at
    each boundary. The taper makes the electrode peaks finite-width and, since
    r*E -> 0 smoothly, guarantees the cumulative integral returns to zero."""
    lo = 0.5 * (1 + np.tanh((r_ - r_i) / sigma_r))
    hi = 0.5 * (1 - np.tanh((r_ - r_o) / sigma_r))
    return lo * hi

rr = np.linspace(r_i, r_o, 10001)
bump_integral = np.trapezoid(bump(rr), rr)

def true_field(B, radii):
    a = (V - B * bump_integral) / np.log(r_o / r_i)
    return a / radii + B * bump(radii)

def raw_signal(B):
    """Raw PEA signal v(r) = (1/r) d(rE)/dr, derived from a real field
    E(r) = window(r) * true_field(B, r), with fixed interior voltage. Because r*v = d(rE)/dr, the
    r-weighted cumulative integral recovers r*E minus its initial value: it equals r*E inside
    the insulation and returns to ZERO outside (E = 0 there). The electrode
    peaks are the d(rE)/dr spikes at the two boundaries, and they move when B
    changes so that the external field stays zero."""
    E = window(r) * true_field(B, r)
    rE = r * E
    # raw signal from a FORWARD difference, so the cumulative-sum integrator
    # below inverts it EXACTLY: cumsum(r*v)*dr recovers rE and returns to zero.
    d_rE = np.diff(rE, prepend=rE[0]) / dr
    return d_rE / r

# Build both traces, then apply ONE common gain so the signal is O(1). A
# single shared scale is required: a per-trace gain would not cancel in dC%.
B_t0, B_t = 0.0, 3.0e6         # space-charge field perturbation grows
raw_t0, raw_t = raw_signal(B_t0), raw_signal(B_t)
gain = max(np.max(np.abs(raw_t0)), np.max(np.abs(raw_t)))

baseline_true = 0.03             # instrumental DC offset, on the O(1) scale
v_t0_raw = baseline_true + raw_t0 / gain
v_t_raw  = baseline_true + raw_t / gain

# ----------------------------------------------------------------------
# Step 3a: baseline from a signal-free region (post-GND quiet tail)
# ----------------------------------------------------------------------
def estimate_baseline(v):
    quiet = r > r_o + 8 * sigma_r
    assert quiet.sum() >= 10, "Insufficient quiet samples"
    return np.mean(v[quiet])

base_t0 = estimate_baseline(v_t0_raw)
base_t  = estimate_baseline(v_t_raw)
v_t0 = v_t0_raw - base_t0
v_t  = v_t_raw - base_t

# ----------------------------------------------------------------------
# Step 3b: r-weighted cumulative integral (correct cylindrical field proxy)
# C(r) = integral_0^r r' v(r') dr'  ->  r*E(r) inside, 0 outside.
# ----------------------------------------------------------------------
# Cumulative integral consistent with the forward-difference raw signal:
# cumsum(r*v)*dr is the exact inverse, so C returns to zero outside.
def cumint(y):
    return np.cumsum(y) * dr

C_t0 = cumint(r * v_t0)
C_t  = cumint(r * v_t)

# ----------------------------------------------------------------------
# Exclusion zone: denominator threshold AND measured electrode-peak width
# ----------------------------------------------------------------------
frac_thresh = 0.20
near_peak = (np.abs(r - r_i) < 4 * sigma_r) | (np.abs(r - r_o) < 4 * sigma_r)
above_thresh = np.abs(C_t0) >= frac_thresh * np.max(np.abs(C_t0))
valid = above_thresh & ~near_peak & dielectric

# ----------------------------------------------------------------------
# Step 4: per-bin percentage change (r-weighted proxy)
# ----------------------------------------------------------------------
eps_guard = 1e-9 * np.max(np.abs(C_t0))
denom = np.where(np.abs(C_t0) < eps_guard,
                 np.sign(C_t0 + (C_t0 == 0)) * eps_guard, C_t0)
dC_pct = (C_t - C_t0) / denom * 100.0

# ----------------------------------------------------------------------
# Field reconstruction: capacitive anchor at volt-on t0
# ----------------------------------------------------------------------
E_t0 = A / r                                  # E(t0, r) [V/m]

E_t_masked = E_t0 * (1.0 + dC_pct / 100.0)
E_t_masked = np.where(valid, E_t_masked, np.nan)

# E_bias(r) quadratic regularization (zero inside the dielectric)
E_bias_0 = 0.05 * np.max(np.abs(C_t0))
def E_bias_quadratic(r):
    b = np.zeros_like(r)
    lo, hi = r < r_i, r > r_o
    b[lo] = E_bias_0 * ((r[lo] - r_i) / (r_o - r_i)) ** 2
    b[hi] = E_bias_0 * ((r[hi] - r_o) / (r_o - r_i)) ** 2
    return b

E_bias_r = E_bias_quadratic(r)
den_reg = C_t0 + E_bias_r
den_reg = np.where(np.abs(den_reg) < eps_guard,
                   np.sign(den_reg + (den_reg == 0)) * eps_guard, den_reg)
E_t_reg = E_t0 * (C_t + E_bias_r) / den_reg

# ----------------------------------------------------------------------
# Space-charge density by differentiating the reconstructed field
# rho(r) = (1/r) d(r eps E)/dr
# ----------------------------------------------------------------------
def rho_cylindrical(E, r, eps):
    return np.gradient(r * eps * E, r) / r

rho_t0 = rho_cylindrical(E_t0, r, eps)        # capacitive -> rho = 0
rho_t  = rho_cylindrical(E_t_reg, r, eps)
rho_t  = np.where(valid, rho_t, np.nan)

# ----------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------
fig, ax = plt.subplots(2, 3, figsize=(15, 7))

# (1) raw signals: note the OUTER peak changes between t0 and t because the
#     outer surface charge must respond to the growing bulk charge
ax[0, 0].plot(tau * 1e6, v_t0_raw, label="v(t0) raw")
ax[0, 0].plot(tau * 1e6, v_t_raw, label="v(t) raw")
ax[0, 0].axhline(base_t0, color="tab:blue", ls=":", lw=1, label="baseline est.")
ax[0, 0].axhline(0, color="k", lw=0.5)
tau_o = (r_o - r_start) / v_s * 1e6
ax[0, 0].axvline(tau_o, color="grey", lw=0.6, ls=":")
ax[0, 0].text(tau_o + 0.05, 0.3, "outer\nelectrode", fontsize=7, color="grey")
ax[0, 0].set_xlabel("tau [us]"); ax[0, 0].set_ylabel("v [a.u.]")
ax[0, 0].set_title("1. Raw signals (outer peak responds to bulk charge)")
ax[0, 0].legend(fontsize=8)

# (2) r-weighted integral: BOTH traces return to zero outside the insulation
ax[0, 1].plot(r * 1e3, C_t0, label="C(t0) = $\\int r\\,v\\,dr$")
ax[0, 1].plot(r * 1e3, C_t, label="C(t)")
ax[0, 1].axhline(0, color="k", lw=0.5)
ax[0, 1].axvline(r_i * 1e3, color="grey", lw=0.6, ls=":")
ax[0, 1].axvline(r_o * 1e3, color="grey", lw=0.6, ls=":")
ax[0, 1].text(4.05, 0.02 * np.max(C_t), "E = 0 outside\n$\\Rightarrow C \\to 0$",
              fontsize=7, color="grey")
ax[0, 1].set_xlabel("radius r [mm]"); ax[0, 1].set_ylabel("C [a.u.]")
ax[0, 1].set_title("2. r-weighted integral: both tails return to zero")
ax[0, 1].legend(fontsize=8)

# (3) dC% with exclusion zone shaded
dC_valid = np.where(valid, dC_pct, np.nan)
ax[0, 2].plot(r * 1e3, dC_valid, color="tab:green")
ax[0, 2].axhline(0, color="k", lw=0.5)
ax[0, 2].fill_between(r * 1e3, -60, 160, where=~valid,
                      color="grey", alpha=0.3, label="excluded")
ax[0, 2].set_xlabel("radius r [mm]"); ax[0, 2].set_ylabel("dC% [%]")
ax[0, 2].set_ylim(-60, 160)
ax[0, 2].set_xlim(r_i * 1e3, r_o * 1e3)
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
ax[1, 0].set_xlabel("radius r [mm]"); ax[1, 0].set_ylabel("E [MV/m]")
ax[1, 0].set_xlim(r_i * 1e3, r_o * 1e3)
ax[1, 0].set_title("4. Reconstructed field: mask vs E_bias(r)")
ax[1, 0].legend(fontsize=8)

# (5) E_bias(r) profile
ax[1, 1].plot(r * 1e3, E_bias_r / np.max(np.abs(C_t0)), color="tab:orange")
ax[1, 1].axvline(r_i * 1e3, color="k", lw=0.5, ls=":")
ax[1, 1].axvline(r_o * 1e3, color="k", lw=0.5, ls=":")
ax[1, 1].set_xlabel("radius r [mm]"); ax[1, 1].set_ylabel("E_bias / max|C(t0)|")
ax[1, 1].set_title("5. E_bias(r) quadratic ramp (0 inside dielectric)")

# (6) space-charge density from differentiating the field
ax[1, 2].plot(r * 1e3, rho_t0, "k--", label="rho(t0)")
ax[1, 2].plot(r * 1e3, rho_t, "o-", ms=3, color="tab:red", label="rho(t)")
ax[1, 2].axhline(0, color="k", lw=0.5)
ax[1, 2].set_xlabel("radius r [mm]"); ax[1, 2].set_ylabel("rho [C/m$^3$]")
ax[1, 2].set_xlim(r_i * 1e3, r_o * 1e3)
ax[1, 2].set_title("6. Charge density: rho = (1/r) d(r eps E)/dr")
ax[1, 2].legend(fontsize=8)

plt.tight_layout()
from pathlib import Path
output = Path(__file__).resolve().parent / "media" / "image1.png"
output.parent.mkdir(exist_ok=True)
plt.savefig(output, dpi=150)
plt.show()

# ----------------------------------------------------------------------
# Consistency checks
# ----------------------------------------------------------------------
outside = (r < r_i - 8 * sigma_r) | (r > r_o + 8 * sigma_r)
print("figure written to media/image1.png")
print(f"valid bulk bins: {valid.sum()} / {N}")
print(f"baseline estimates: t0={base_t0:.4f}, t={base_t:.4f} (true={baseline_true})")
print(f"max |C(t0)| outside insulation: {np.max(np.abs(C_t0[outside])):.3e}  (should be ~0)")
print(f"max |C(t)|  outside insulation: {np.max(np.abs(C_t[outside])):.3e}  (should be ~0)")

# Relative checks detect a large tail even when arbitrary-unit values are small.
for label, C in [("t0", C_t0), ("t", C_t)]:
    residual = np.max(np.abs(C[outside])) / np.max(np.abs(C[dielectric]))
    print(f"{label}: relative outside residual = {residual:.3e}")
    assert residual < 1e-4, "Outside residual is too large"
for B in (B_t0, B_t):
    voltage = np.trapezoid(true_field(B, rr), rr)
    assert np.isclose(voltage, V, rtol=1e-7)
assert np.isfinite(dC_pct[valid]).all()
print("PASS: full electrode windows, outside residual, fixed voltage, finite bulk ratio")
