# Changelog

All notable changes to CREAMpy are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added

**`creampy.adoption.network_platform` — two-sided network-effects platform model**
- `NetworkPlatformModel` class: 7-equation coupled system (provider Bass +
  quality function + critical mass gate + downstream farmer Bass + cross-side
  spillover feedback)
- `NetworkPlatformParams` dataclass: p_p, q_p, M_p (provider side); sigma,
  lambda_q, S_crit (network/quality); p_f, q_f, M_f_max, ptrs (farmer side);
  N_p0 seed support
- `NetworkPlatformResult` / `NetworkPlatformYearResult`: per-year provider
  coverage S(t), quality Q(t), effective farmer market, farmer adoption; plus
  peak_year, crit_mass_year
- 9 analytical validation cases covering all degenerate cases including the
  diffusion-peak timing test that guards the q_f normalisation invariant

**Evaluation harness**
- `eval/eval_network_platform.py`: 9 analytical tests + grid-search calibration
  against M-Pesa Kenya synthetic data
- `eval/eval_network_platform.ps1`: PS1 orchestrator with three phases; optional
  GSMA real-data extraction via openpyxl
- `eval/data/mpesa_kenya_synthetic.csv`: 2007–2020 reference dataset from CBK /
  GSMA published reports; structural analog for LMIC platform calibration

### Fixed
- `NetworkPlatformModel._farmer_step`: imitation term `q_f` now uses normalised
  adoption fraction rather than absolute count — without the fix, any q_f > 0
  caused the entire farmer market to saturate within two years of launch

---

## [2.0.0] — 2026-12-10

Breaking: outputs change for most runs. Version 1.0.0 (tag `v1.0.0`, commits
`b4f371f`..`8894a2b`) has the known defects below; see README "Known issues"
for affected outputs, worked examples and how to identify affected runs.

### Fixed
- **KI-1 Bass imitation basis.** `BassModel._step` now uses q·A(t−1)/ceiling
  (share of eventual adopters, Bass 1969) instead of q·A(t−1). 1.0.0
  understated adoption whenever ceiling < 1. The old form is available as
  `BassParams(imitation_basis="total_population")` (also on
  `TwoStageBassParams`, `MCBassParams`, `MCTwoStageParams`).
- **KI-2 Yield-to-K.** `k_from_yield_gain(dy, epsilon, dc=0.0, *, convention="dream")`
  now implements DREAM/ANP j→k, K = ΔY/ε − ΔC/(1+ΔY). The 1.0.0 formula
  dy/(1+dy) is `convention="unit_cost"`. `epsilon` is required, so 1.0.0-style
  one-argument calls raise `TypeError`. CLI: `--yield-gain` uses `--epsilon`;
  new `--cost-change` and `--k-convention`. (The Docker Compose example's
  `--yield-gain 0.15` with the default ε = 0.5 now gives K = 0.30, was 0.130.)
- **KI-3 J-shift.** `shift_type="J"` now converts J to K = J/ε and uses the
  K-shift PS/CS split; 1.0.0 kept K = J and swapped the split. J/ε > 1 is
  rejected.
- **KI-4 Citation.** DREAM manual is Wood, You & Baitx (2001), *DREAM User
  Manual*, IFPRI (hdl 10568/155755); the "Wood, Maredia & Pardey" reference is
  removed from CITATION.cff, README and docstrings.
- **KI-5 Second-order term.** The welfare correction uses the realised shift
  K·A_t (DREAM manual p. 46 time path, with k^MAX = c·p·A^MAX from eq. 4)
  instead of K; 1.0.0 overstated welfare in partial-adoption years by the
  factor (1 + 0.5·K·Z)/(1 + 0.5·K·A_t·Z), at most 0.5·K·Z (1.9 % for K = 0.15,
  ε = |η| = 0.5). The
  DREAMpy parity vector TV4 expectation changes explicitly from 126,352,930 to
  125,584,988 (−0.61 %); the change moves toward DREAM's per-year shift
  k_t (manual p. 46).
- **KI-6 NetworkPlatformModel docs.** Q(t)/`lambda_q` were computed but never
  used; documented as diagnostic only (no equation change — the intended use
  of Q is not specified). Equation [6] in the docstring now matches the
  normalised code; the false degenerate-case claims are replaced by ones that
  hold and are tested; `A_f` documented as a count; `new_farmers` capped at the
  remaining market.
- **KI-7 Bass edge cases.** `new_frac` capped at the remaining market; a
  `ceiling_series` that falls below current adoption no longer resets adoption
  down to it; `continuous_peak_offset` uses the effective q of the imitation
  basis.

### Fixed during review (before release)
- CLI: `--yield-gain` with `--shift-type J` divided the yield-derived K by ε a
  second time (0.10 at ε 0.5 gave NPV 42,000 instead of 20,500) or crashed
  with a traceback; the combination is now rejected with `ERROR:` and exit 2,
  and model/conversion errors are reported the same way.
- `k_from_yield_gain` and `ClosedEconomy` reject NaN/inf inputs.
- A J input above 1 is accepted when J/ε ≤ 1 (the raw K ≤ 1 check no longer
  applies to J).
- `model_version` added to `NetworkPlatformResult` and `SeirResult`.

### Documentation
- ΔC is defined as the cost change per unit of base output ÷ price (cost
  change per ha as a share of base revenue per ha), per the manual's import
  formula, not the percentage change in the input bill.
- Examples and README quick start convert yield to K at the model's own ε.
- The legacy options are documented as restoring the v1.0.0 imitation term and
  K value only, not every v1.0.0 output.
- "NPV" is the present value of gross benefits (no cost stream); no research
  lag or depreciation is modelled — stated in README.
- The claims "mathematically equivalent to DREAMpy" and "divergence < 0.5 %
  vs DREAMpy" are withdrawn: no comparison run is recorded. README now states
  what CI tests.

### Added
- `model_version` on `ModelResult`, `BassResult`, `MCResult` and in
  `MCResult.summary()`, CLI `--out-json` and the `to_dreampy_csv` header.
- `creampy.AFFECTED_VERSIONS` and `ModelResult.affected_by_known_issues`.
- `ClosedEconomy.vertical_shift()`.
- `tests/test_known_issues.py`: worked numeric checks against closed forms and
  exact linear-curve areas, plus network-platform degenerate cases (the
  σ = 0, S_crit = 0 two-stage identity fails on 1.0.0 and passes on 2.0.0).

### Changed tests
- `test_tc6_jshift_partition_reverses` (and CLI validation case TC6) asserted
  the defective J-shift share swap; replaced by `test_tc6_jshift_equals_kshift_over_eps`.
- `test_k_from_yield_gain_*` asserted the 1.0.0 one-argument API and
  dy/(1+dy); updated to the new signature, with the old value checked under
  `convention="unit_cost"`.

---

## [1.0.0] — 2026-05-11

> **Known defects — superseded by 2.0.0.** See README "Known issues" (KI-1..KI-7).

Initial public release.

### Added

**`creampy` — DREAM Closed Economy welfare model**
- `ClosedEconomy` class: discrete annual partial-equilibrium surplus model
- `ModelParams` dataclass: K, ε, η, P0, Q0, adoption schedule, discount rate, base year, scenario, shift type, price/qty growth
- `ModelResult` / `YearResult` dataclasses: per-year ΔPS/ΔCS/ΔW flows and NPV totals
- K-shift (parallel cost reduction) and J-shift (horizontal yield-augmenting) welfare partitions
- `k_from_yield_gain()` helper: converts proportional yield gain to K coefficient
- CLI (`python -m creampy`): `--validate`, `--k`/`--yield-gain`, `--price`, `--qty`, `--shift-type`, `--out-json`
- 12 closed-form analytical validation cases; all pass to float precision

**`creampy.adoption` — Bass diffusion adoption model**
- `BassModel` class: discrete annual Bass diffusion with ceiling and ptrs
- `BassParams` dataclass: p (innovation), q (imitation), ceiling, ptrs, t0, years
- `BassResult` / `BassYearResult`: per-year new_frac, cumul_frac, risk_adj_frac; peak_year
- 9 analytical validation cases including pure-innovation closed-form, ceiling enforcement, and peak timing

**`creampy.adoption.pipeline` — full pipeline and DREAMpy export**
- `Pipeline` class: Bass → ClosedEconomy in one call (Path A, fully in Python)
- `to_dreampy_table()`: year → adoption fraction dict for DREAMpy Excel import (Path B)
- `to_dreampy_csv()`: adoption schedule CSV with column documentation for DREAMpy

**Infrastructure**
- `Dockerfile` and `docker-compose.yml`: containerised, Excel-free deployment
- `eval/eval_vs_dreampy.py`: two-mode cross-validation harness against IFPRI DREAMpy v2.2.3
- `CITATION.cff`: academic citation metadata
- GitHub Actions CI: Python 3.9 / 3.11 / 3.12 matrix

### Implementation notes
- Derived from first principles: Alston-Norton-Pardey (1995) Ch. 4–5 and the IFPRI DREAM manual (Wood, You & Baitx 2001)
- ~~Cross-validated against IFPRI DREAMpy v2.2.3 on four canonical test vectors; divergence < 0.5 %~~
  (withdrawn in 2.0.0: no recorded run backs this figure)
- Zero runtime dependencies; Python ≥ 3.9; `openpyxl` optional for DREAMpy eval mode only
