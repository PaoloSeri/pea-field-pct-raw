# PEA raw-signal field percentage change

Estimate the **percentage change of the local electric field** from raw pulsed
electroacoustic (PEA) signals, **without deconvolution**. Intended for real-time
field-stabilization checks on HVDC cables and flexible joints (companion to IEEE
Std. 1732:2017). It tells you *whether* and *when* the field is changing, so you
know when to run the full offline deconvolution.

## Method

Given raw traces `v(t, tau)` at successive times `t` (unchanged pulse, gain,
averaging, coupling, thermal profile), with `tau` the acoustic time-of-flight:

1. **Acquire** raw traces and subtract the baseline of each, using a signal-free
   region (not the whole-trace mean).
2. **Map `tau` to radius `r`** (cylindrical geometry uses absolute radius, not depth).
3. **Integrate cumulatively** with the geometry-appropriate weight:
   - planar: `C_pl(t, x) = ∫ v(t, x') dx'`
   - cylindrical: `C_cyl(t, r) = ∫ r' v(t, r') dr'`
4. **Per-bin percentage change** against a reference time step `t0`:
   `dC%(t, r) = 100 * (C(t, r) - C(t0, r)) / C(t0, r)`

For cylindrical geometry the radius weight is required for the percentage change,
not just for the absolute field. A constant sound velocity cancels in the ratio;
the radius weight `r(tau)` does not, so it must be estimated (to first order, linear
between the two electrode peaks).

The field follows from a capacitive anchor at volt-on, valid only when no space
charge is present at `t0` (for coaxial cable `E(t0, r) = V / ln(r_o/r_i) / r`):

```
E(t, r) = E(t0, r) * (1 + dC%(t, r) / 100)
```

Exclude near-electrode and near-zero-denominator bins, where the ratio diverges.

## Quick start

```bash
python demo.py
```

Requirements: `numpy`, `matplotlib`. Writes the example figure to `media/image1.png`.

![Method output on synthetic signals](media/image1.png)

## Validity

- Pulse, coupling, acoustic path and thermal profile unchanged between `t` and `t0`.
- Same boundary voltage for the states being compared.
- Near-flat measurement response (the lower cutoff is the concern; DC coupling avoids
  it). Attenuation, dispersion and ringing are not corrected; ringing survives
  integration.
- Rough real-time estimates only. For absolute field or charge, use Fourier/Laplace
  deconvolution.

## Files

```
.
├── README.md
├── demo.py                              # reference implementation + demo figure
├── media/image1.png                     # six-panel example figure
└── PEA_raw_field_change_method_v3.md    # full method note (also .docx)
```

## Reference

- IEEE Std. 1732:2017 — space-charge measurement; this method supports its
  field-stabilization checks.

## Contributors

P. Seri (method), N. Hozumi, G. Mazzanti
