# PEA raw-signal field percentage change

Estimate the **percentage change of the local electric field** from raw pulsed
electroacoustic (PEA) signals, **without deconvolution**. Intended for real-time
field-stabilization checks during HVDC cable and flexible-joint measurements
(companion to IEEE Std. 1732:2017).

A stationary raw signal cannot produce a moving deconvolved field. This tool gives a
fast, reproducible first-hand estimate of *whether* and *when* the field is changing,
so you know when to run the full offline deconvolution.

## The method in four steps

Given raw traces `v(t, tau)` acquired at successive times `t` (same pulse, gain,
averaging, coupling, thermal profile), with `tau` the acoustic time-of-flight:

1. **Acquire** raw signals at each time step.
2. **(Optional) Map `tau` to depth** `r` once via the sound velocity. This only labels
   the axis; the velocity cancels in the ratio, so it is not needed for the calculation.
3. **Remove the baseline, then integrate cumulatively** along the trace:
   `C(t, tau) = integral_0^tau v(t, tau') dtau'`. The running integral keeps spatial
   resolution.
4. **Compute the per-bin percentage change** against a reference time step `t0`:
   `dC%(t, tau) = (C(t, tau) - C(t0, tau)) / C(t0, tau) * 100`.

The field at a later time follows from the capacitive anchor at volt-on
(`E(t0, r)` known from geometry and voltage alone; for coaxial cable
`E(t0, r) = V / ln(r_o/r_i) / r`):

```
E(t, r) = E(t0, r) * (1 + dC%(t, r) / 100)
```

## What it does and does not do

| | |
|---|---|
| **Good for** | Real-time tracking of the maximum field percentage change; deciding when the field has stabilized; a sanity check on the deconvolved result. |
| **Not for** | Absolute quantitative field or charge values. Use Fourier/Laplace deconvolution for those. |

The two-stage workflow: this method is stage 1 (fast, on-site); standard deconvolution
is stage 2 (offline, quantitative).

## Example

`make_example_figure.py` is a self-contained demo on synthetic signals. Two
opposite-sign electrode peaks (HV +, GND -) bound a growing bulk space-charge feature,
with a small instrumental DC offset added.

![Method output on synthetic signals](media/image1.png)

Six panels, left to right, top to bottom:

1. Raw signals with the baseline estimated from the post-GND quiet tail.
2. Cumulative integral with the denominator threshold.
3. Per-bin `dC%` with excluded (near-electrode / near-zero) zones shaded.
4. Reconstructed field: masked vs `E_bias(r)`-regularized.
5. The `E_bias(r)` quadratic ramp (zero inside the dielectric).
6. Space-charge density from differentiating the reconstructed field.

## Quick start

```bash
python make_example_figure.py
```

Requirements: `numpy`, `matplotlib`. The script writes the figure to
`media/image1.png` and prints the recovered baseline and the number of valid bulk bins.

## Safeguards implemented in the reference script

These are the points raised during the review exchange, each implemented in code:

| Safeguard | Source | Implementation |
|---|---|---|
| Baseline from a signal-free region, not the whole-trace mean | N. Hozumi | `estimate_baseline()` (post-GND tail) |
| Exclusion zone from a denominator threshold **and** the measured electrode-peak width | P. Seri | `frac_thresh` + `n_peak_sigma` guard band |
| `E_bias(r)` quadratic regularization as an alternative to masking | N. Hozumi | `E_bias_quadratic()` + regularized ratio |
| Space-charge density by differentiating the reconstructed field | N. Hozumi | `rho_cylindrical()`, cylindrical Gauss's law `rho = (1/r) d(r eps E)/dr` |
| Capacitive field anchor at volt-on | P. Seri | `E_t0 = V / ln(r_o/r_i) / r` |

## Validity conditions

- **Stationary transfer function**: pulse, coupling, acoustic path unchanged between `t` and `t0`.
- **Fixed thermal/acoustic profile**, so the sound velocity is time-invariant and the same physical point maps to the same `tau` bin.
- **Same boundary voltage** for both states being compared.
- **Near-flat measurement response**. The concern is the *lower* cutoff (e.g. a high-pass filter around 100 kHz), not the upper one; a DC-coupled amplifier and scope avoid it. Ringing from a non-flat response survives integration and normalization.

## Limitations

- Rough, real-time estimates only; not absolute field or charge values.
- Sensitive to baseline offset and tilt, which accumulate during integration. Estimate the baseline from signal-free regions.
- Near-electrode and near-zero-denominator regions must be excluded; the ratio diverges there. The same exclusion should apply to current IEEE 1732 practice.
- Acoustic dispersion is not corrected; sharp field gradients are under-estimated. Consistent dispersion acts as a fixed low-pass filter on the result.
- The volt-on reference is valid only when no space charge is present at `t0`. Otherwise use the difference between signals at two bias voltages, taken between the last trace before a *rapid* voltage step and the first trace immediately after it.
- In cylindrical geometry the simple cumulative integral does not return to zero (the two electrode peaks have unequal areas); this is harmless for percentage changes, which subtract a constant. The `r`-weighted integral `integral r' v(r') dr'` is needed only for the absolute field.

## Files

```
.
├── README.md
├── make_example_figure.py        # reference implementation + demo figure
├── media/
│   └── image1.png                # six-panel example figure
└── PEA_raw_field_change_method_v3.md   # full method note (also .docx)
```

## Related standards

- **IEEE Std. 1732:2017** — space-charge measurement; this method supports its field-stabilization checks.
- **P3987** (prospective) — proposed home for this raw-signal estimate as a reference tool alongside the deconvolved signal.

Suggested stabilization cadence (per G. Rizzo / P. Romano): check every hour, excluding
the first hour, where charge dynamics are too fast.

## Contributors

- **P. Seri** — method.
- **N. Hozumi** — implementation comments and limitations.
- **G. Mazzanti** — two-stage workflow framing and formal remarks.

## License

To be chosen (e.g. MIT or CC-BY-4.0 for a standards-supporting reference). Add a
`LICENSE` file before publishing.
