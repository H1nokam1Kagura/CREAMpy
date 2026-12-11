# CREAMpy

**Crops Research Economic Adoption Model — Python edition**

[![CI](https://github.com/H1nokam1Kagura/CREAMpy/actions/workflows/ci.yml/badge.svg)](https://github.com/H1nokam1Kagura/CREAMpy/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Bass diffusion adoption model + DREAM closed-economy welfare model, all in Python.
No Excel. No proprietary runtime. Zero runtime dependencies.

```bash
git clone https://github.com/H1nokam1Kagura/CREAMpy && cd CREAMpy
pip install -e ".[dev]"
python -m creampy --validate     # 36 tests, all pass
python examples/full_pipeline.py # end-to-end Bass → welfare example
```

**Three adoption models, one welfare engine:**

```
BassModel(p, q, ceiling, ptrs)          →  standard S-curve adoption
                                                    ↓
NetworkPlatformModel(p_p, q_p, M_p,     →  two-sided platform with
    sigma, S_crit, p_f, q_f, M_f_max)       critical mass & spillover
                                                    ↓
ClosedEconomy(K, ε, η, P0, Q0)          →  NPV of ΔPS + ΔCS
```

> **Known issues in v1.0.0 — fixed in v2.0.0.** Results produced by CREAMpy
> 1.0.0 (every commit up to `8894a2b`, git tag `v1.0.0`) are affected by
> defects in the Bass step, the yield-to-K helper, the J-shift, the
> second-order welfare term and the network-platform documentation. See [Known issues](#known-issues-v100) for what
> each changes and how to tell whether a stored run is affected.

**Two execution paths:**
- **Path A** — fully in Python: `Pipeline(bass_params, model_params).run()`
- **Path B** — DREAMpy handoff: `to_dreampy_csv(bass_result, "adoption.csv")` → paste into DREAMpy Excel

---

## What is this?

CREAMpy computes the distribution of welfare gains between farmers (producer
surplus ΔPS) and consumers (ΔCS) when a crop research programme delivers a
technology — a new variety, input, or practice — that shifts the agricultural
supply curve.

The model is a from-specification Python implementation of the closed-economy
case from the **DREAM** (Dynamic Research Evaluation for Management) methodology
developed at IFPRI. It implements the closed-economy surplus equations of the
DREAM manual and Alston, Norton & Pardey (1995). A harness for comparing it
with IFPRI DREAMpy v2.2.3 is included, but no comparison run is recorded in
this repository (see [Validation](#validation)).

**Scope and limits.** "NPV" here is the present value of the *gross* welfare
benefit stream (ΔPS + ΔCS). There is no research-cost stream, so it is not a
net present value of the investment, an IRR or a benefit-cost ratio. There is
no research lag or depreciation of the shift: the caller's adoption schedule
carries all timing (DREAM's research lag, adoption, maximum and decline lags
must be built into `adoption_fracs`).

**Typical use**: given an agricultural research programme with a known yield improvement,
adoption curve, and market parameters, estimate the NPV of producer and consumer
welfare gains over a 15–25 year horizon.

For **platform investments** (digital weather services, data-sharing networks,
market-linking platforms), use `NetworkPlatformModel` — a coupled two-sided
market model where provider adoption gates consumer adoption, and consumer
uptake feeds back to recruit more providers. Calibrated against M-Pesa Kenya
(2007–2020) as the best available LMIC platform dataset.

---

## Known issues (v1.0.0)

**Affected:** CREAMpy `1.0.0` — every commit from `b4f371f` (initial release,
2026-05-11) to `8894a2b` (2026-12-09), tagged `v1.0.0`. All of them report
`creampy.__version__ == "1.0.0"`. **Fixed in:** `2.0.0`.
`creampy.AFFECTED_VERSIONS` lists the affected version strings.

| ID | Defect in 1.0.0 | Fixed behaviour (2.0.0) | Outputs changed | Direction (public example) |
|----|-----------------|-------------------------|-----------------|----------------------------|
| KI-1 | Bass step multiplied q by A(t−1), the share of *all* farmers: a(t) = [p + q·A(t−1)]·[ceiling − A(t−1)]. Textbook Bass (Bass 1969) uses the share of *eventual* adopters, A(t−1)/ceiling. Same only when ceiling = 1. | a(t) = [p + q·A(t−1)/ceiling]·[ceiling − A(t−1)]. The old imitation term is available as `BassParams(imitation_basis="total_population")`; it restores the v1.0.0 adoption path only where KI-7 does not apply (see below). | Every Bass, two-stage Bass and Monte Carlo adoption schedule with ceiling < 1 (or a `ceiling_series`), and every welfare NPV built on one. | 1.0.0 diffused too slowly, so it **understated** adoption and NPV. p=0.03, q=0.38, ceiling=0.65: A(10) 0.3811 → 0.5087. `Pipeline` docstring example in `adoption/pipeline.py` (ceiling 0.70, t0 2025): NPV_W 66.33 M → 85.33 M (+29 %; KI-5 included); `examples/full_pipeline.py` (t0 2027): 50.62 M → 67.17 M. Two-stage example (ceilings 0.60 × 0.75): 4.13 M → 17.91 M (×4.3). |
| KI-2 | `k_from_yield_gain(dy)` returned dy/(1+dy) (unit-cost view, ignores ε) and was documented as DREAM's yield-to-K conversion. | DREAM/ANP j→k: K = ΔY/ε − ΔC/(1+ΔY), `k_from_yield_gain(dy, epsilon, dc=0)`. Unit-cost view kept as `convention="unit_cost"`. One-argument calls now raise `TypeError`. | K, and so every welfare output, wherever K came from `k_from_yield_gain` or the CLI `--yield-gain`. | With ε = 1, 1.0.0 **understated** K: ΔY = 0.42 gives 0.296 vs 0.42; ΔY = 0.15 gives 0.130 vs 0.15. With ε < 1 the gap is larger (ΔY = 0.15, ε = 0.5: 0.130 vs 0.30). |
| KI-3 | `shift_type="J"` kept K = J and swapped the PS/CS shares. Neither ANP nor DREAM does this: a parallel horizontal shift J of a linear supply curve is the same curve as a vertical shift K = J/ε, with the K-shift split. | J converted to K = J/ε; K-shift split. | ΔPS, ΔCS and ΔW of every run with `shift_type="J"`. | Size wrong by a factor 1/ε and split reversed. J = 0.10, ε = 0.5, η = −0.2: ΔW 10.07 M → 20.29 M; producer share 71 % → 29 %. |
| KI-4 | CITATION.cff, README and docstrings cited "Wood, S., Maredia, M. & Pardey, P.G. (2001), … DREAM version 3.0", which could not be found. | Wood, S., You, L. & Baitx, W. (2001). *DREAM User Manual* (Version 3). IFPRI. https://hdl.handle.net/10568/155755 | Citations only; no numbers. | — |
| KI-5 | Second-order term used the full K, 1 + 0.5·K·Z, even when only a share A_t had adopted. DREAM applies the year's shift k_t, a fraction of k^MAX = c·p·A^MAX (manual eq. 4) following the adoption profile (unnumbered time-path equations, manual p. 46). | correction = 1 + 0.5·K·A_t·Z; exact for linear curves. | ΔPS, ΔCS, ΔW in every year with 0 < A_t < 1. | 1.0.0 **overstated** welfare in year t by the factor (1 + 0.5·K·Z)/(1 + 0.5·K·A_t·Z), at most 0.5·K·Z (1.9 % for K = 0.15, ε = \|η\| = 0.5). 10-year linear ramp, K = 0.15, ε = \|η\| = 0.5: NPV_W 126.35 M → 125.58 M (−0.6 %). |
| KI-6 | `NetworkPlatformModel`: platform quality Q(t) and `lambda_q` were computed but never used, so adoption was identical for any λ; the docstring's equation [6] (un-normalised q_f·A_f) and degenerate cases ("λ large → two independent Bass curves", "M_p = 1, S_crit = 0 → standard Bass") did not describe the code; `A_f` was documented as a fraction but holds a count. | No equation change (the intended use of Q is not specified). Docs now state Q is diagnostic only; equation [6] and the degenerate cases corrected and tested (σ = 0, S_crit = 0 equals the two-stage Bass pipeline; N_p0 = M_p equals standard Bass); `A_f` documented as a count; `new_farmers` capped at the remaining market. | Adoption numbers unchanged (the farmer step was already normalised), except `new_farmers` where p_f + q_f·share > 1. Any sensitivity run over `lambda_q` showed no effect because λ had none. | — |
| KI-7 | Bass: `new_frac` not capped when p + q·share > 1 (cumulative was capped); a `ceiling_series` below current adoption reset cumulative adoption down to it; `continuous_peak_offset` did not match the discrete path when ceiling < 1. | `new_frac` capped; adoption held (no un-adoption) when the ceiling falls; peak offset uses the effective q of the chosen basis. | `new_frac`, `peak_new_frac`, `peak_year` in those edge cases; cumulative adoption only with a falling `ceiling_series` (never produced by `TwoStagePipeline`). | Edge cases only. |

**How to tell whether a stored run is affected**

- `ModelResult.run_uid` has always embedded the version:
  `dream_closed_economy__<scenario>__<version>__<date>`. A `run_uid` containing
  `__1.0.0__` is affected. CLI `--out-json` files carry the same `run_uid`.
- From 2.0.0, `ModelResult`, `BassResult` and `MCResult` (and
  `MCResult.summary()`) also carry `model_version`, the CLI JSON has a
  `model_version` key, and `to_dreampy_csv` writes `# creampy
  model_version=...` in its header. `ModelResult.affected_by_known_issues` is
  True for versions in `creampy.AFFECTED_VERSIONS`.
- Adoption schedules from 1.0.0 (`BassResult`, `to_dreampy_table`,
  `to_dreampy_csv`, Monte Carlo runs) did **not** record a version. Treat any
  such schedule produced before 2026-12-10 with a ceiling < 1 as affected
  (KI-1), unless you know it came from 2.0.0 or later.
- Which defects apply to a given 1.0.0 run: KI-1 if a Bass ceiling < 1 was
  used; KI-2 if K came from `k_from_yield_gain` / `--yield-gain`; KI-3 if
  `shift_type="J"`; KI-5 if any year had 0 < adoption < 1; KI-6 if
  `NetworkPlatformModel` results were interpreted as depending on `lambda_q`;
  KI-7 only in the edge cases listed.
- To reproduce a 1.0.0 number exactly, check out tag `v1.0.0`. The 2.0.0
  legacy options restore two inputs only: `imitation_basis="total_population"`
  restores the v1.0.0 imitation term (cumulative and risk-adjusted adoption are
  identical to 1.0.0 for constant or rising ceilings), and
  `convention="unit_cost"` restores the v1.0.0 K value. They do NOT restore
  `continuous_peak_offset`, uncapped `new_frac` (KI-7), the falling-ceiling
  reset (KI-7), the J-shift (KI-3) or the full-K second-order term (KI-5), so
  welfare from 2.0.0 with legacy options still differs from 1.0.0 whenever
  0 < A_t < 1 (e.g. two-stage example 4.07 M vs 4.13 M).

No DREAMpy comparison run is recorded in the repository for either version.
KI-5 moves the DREAMpy test vector TV4 (10-year ramp) from 126,352,930 to
125,584,988 (−0.61 %), toward DREAM's per-year shift k_t = k_max·A_t.

---

## Mathematical model

### Supply shift conventions

Two shift types are supported.

**K-shift** — parallel cost reduction (default)
The supply curve shifts *down* by a fraction K of the unit price. This models
a technology that reduces per-unit production cost: disease-resistant varieties
that cut crop losses, fertiliser efficiency gains, or labour-saving inputs.

**J-shift** — horizontal output expansion (yield-augmenting)
The supply curve shifts *right* by a fraction J of base quantity. For a linear
supply curve with elasticity ε, a parallel horizontal shift J is the *same
curve* as a parallel vertical shift K = J/ε (ANP 1995 Ch. 5; the DREAM
manual's "j → k" conversion). CREAMpy therefore converts J to K = J/ε; the
producer/consumer split is the K-shift split. Pass J in the `K` field with
`shift_type="J"`.

### Core equations (ANP 1995, Ch. 4–5 — linear curves, parallel shift)

```
K          = J / ε  if shift_type = "J", else the K input
K_t        = K · A_t                  realised shift in year t (DREAM manual p. 46)
denom      = ε − η                    (ε > 0, η < 0  →  denom > 0)
Z          = ε · |η| / denom          surplus shape factor
correction = 1 + 0.5 · K_t · Z        second-order area correction

Welfare partition (K and J alike):
  ps_share = |η| / denom              producers gain less when supply is elastic
  cs_share =  ε  / denom

Annual welfare:
  ΔPS_t = K_t · P0_t · Q0_t · ps_share · correction
  ΔCS_t = K_t · P0_t · Q0_t · cs_share · correction
  ΔW_t  = ΔPS_t + ΔCS_t

NPV:
  NPV_x = Σ_t [ ΔX_t / (1 + r)^(t − base_year) ]   x ∈ {PS, CS, W}
```

Where:
- `K` — supply shift at full adoption, proportion of price (see *Yield gain to K*)
- `ε` (epsilon) — supply elasticity (positive)
- `η` (eta) — demand elasticity (negative)
- `P0_t` — baseline producer price at time t (USD/tonne)
- `Q0_t` — baseline production quantity at time t (tonnes)
- `A_t` — adoption fraction in year t (0–1, caller-supplied)
- `r` — annual discount rate

With linear supply and demand and a parallel shift these expressions are
exact (they equal ANP's ΔCS = P0Q0·Z_ANP(1 + 0.5·Z_ANP·|η|) with
Z_ANP = K_t·ε/(ε+|η|)). Note that CREAMpy's `Z` = ε|η|/(ε+|η|) = Z_ANP·|η|/K_t.

### Yield gain to K

DREAM and ANP convert a proportional yield gain ΔY and a cost change ΔC to a
vertical shift with the "j → k" formula. ΔC is the change in production cost per unit of base output divided by the price — equivalently the change in cost per hectare as a share of base revenue per hectare (+ = increase); it is NOT the percentage change in the input bill (the manual's
import formula, p. 33: cost change ÷ commodity price):

```
K = ΔY / ε − ΔC / (1 + ΔY)
```

`k_from_yield_gain(dY, epsilon, dC=0.0)` performs this conversion. Pass the
supply elasticity of the market you model (the examples do). DREAM's j → k
dialog defaults ε to 1.0 (Alston et al. 1995), giving K = ΔY; use 1.0 only if
you deliberately follow that convention. The result must be in [0, 1] to be
used as `ModelParams.K`; a net adverse change (K < 0) is not supported.
The unit-cost view, K = (ΔY − ΔC)/(1 + ΔY), which ignores ε, is available
as `convention="unit_cost"`; it is what v1.0.0 returned by default.

---

## Quick start

```python
from creampy import ClosedEconomy, ModelParams, k_from_yield_gain

params = ModelParams(
    K              = k_from_yield_gain(0.15, 0.5),  # 15 % yield gain at the model ε=0.5 → K = 0.30
    epsilon        = 0.5,                       # supply elasticity
    eta            = -0.5,                      # demand elasticity
    P0             = 200.0,                     # baseline price (USD/tonne)
    Q0             = 1_000_000.0,               # baseline quantity (tonnes)
    years          = list(range(2025, 2040)),
    adoption_fracs = [min(1.0, i / 10) for i in range(1, 16)],
    discount_rate  = 0.05,
    base_year      = 2025,
)
result = ClosedEconomy(params).run()

print(f"NPV welfare:          USD {result.npv_W:>16,.0f}")
print(f"  Producer surplus:   USD {result.npv_PS:>16,.0f}")
print(f"  Consumer surplus:   USD {result.npv_CS:>16,.0f}")
```

### CLI

```bash
# Validate implementation against 9 analytical test cases:
python -m creampy --validate

# Quick run with defaults (ε=0.5, η=-0.5, 10-year ramp):
python -m creampy --k 0.15 --price 200 --qty 1000000

# From yield gain (DREAM j→k with --epsilon), write results to JSON:
python -m creampy --yield-gain 0.15 --epsilon 1.0 --price 200 --qty 1000000 --out-json result.json

# J-shift scenario (--k is J, converted to K = J/epsilon):
python -m creampy --k 0.06 --epsilon 0.5 --shift-type J --price 150 --qty 500000
```

### Installation

```bash
# From source:
git clone https://github.com/H1nokam1Kagura/CREAMpy
cd CREAMpy
pip install -e ".[dev]"

# Run tests:
pytest
```

No runtime dependencies. Python ≥ 3.9. `openpyxl` is optional and only needed
for the DREAMpy cross-validation harness in `eval/`.

---

## Validation

### Analytical (9 closed-form test cases)

All test cases have exact analytical solutions derivable by hand from the model
equations. Run them with:

```bash
python -m creampy --validate
# or
pytest tests/
```

| Case | Test | Property verified |
|------|------|-------------------|
| TC1 | K = 0 | ΔPS = ΔCS = ΔW = 0 |
| TC2 | adoption = 0 | ΔW = 0 |
| TC3 | ε = \|η\| = 0.5 | ΔPS = ΔCS; ΔW = exact formula |
| TC4 | K-shift, inelastic demand (η=−0.2) | PS/CS = \|η\|/ε = 0.4 |
| TC5 | K-shift, elastic demand (η=−1.5) | PS/CS = \|η\|/ε = 3.0 |
| TC6 | J-shift J=0.005, ε=0.5 | ΔW equals K-shift with K = J/ε = 0.01; PS/CS = \|η\|/ε = 0.4 |
| TC7 | Single-year, t = base\_year | NPV = ΔW (pv\_factor = 1) |
| TC8 | Double Q0 | NPV doubles |
| TC9 | Double P0 | NPV doubles |

### Cross-validation against IFPRI DREAMpy v2.2.3 (Mode B)

The evaluation harness in `eval/eval_vs_dreampy.py` runs four canonical test
vectors through both CREAMpy and DREAMpy and compares ΔPS, ΔCS, and NPV_W.
The harness tolerance is 2 % by default. It needs the proprietary DREAMpy
executable, so it does not run in CI, and no run of it is recorded in this
repository. What CI does test: the closed-form cases above and
`tests/test_known_issues.py`, which checks the welfare equations against exact
areas under linear supply and demand curves. See `eval/` for instructions.

```bash
python eval/eval_vs_dreampy.py --dreampy-exe /path/to/DREAMpy.bat \
    --tolerance 0.02 --report eval_report.md
```

---

## Relationship to DREAMpy and ANP

### DREAM — the methodology

**DREAM** (Dynamic Research Evaluation for Management) is an economic surplus
methodology developed at IFPRI in the 1990s–2000s for evaluating the returns to
agricultural research investment. The canonical reference is:

> Wood, S., You, L. & Baitx, W. (2001). *DREAM User Manual* (DREAM Version 3).
> IFPRI, Washington DC, January 2001. https://hdl.handle.net/10568/155755

The methodology originated in the theoretical work of Alston, Norton & Pardey:

> Alston, J.M., Norton, G.W. & Pardey, P.G. (1995). *Science Under Scarcity*.
> Cornell University Press. Chapter 4–5.

### DREAMpy — the IFPRI reference implementation

**DREAMpy** is a Windows application distributed by IFPRI that implements the
full DREAM model family in a macro-enabled Excel workbook plus a bundled Python
runtime. It supports closed- and open-economy models, multiple commodities,
spill-in/spill-out, and an Excel-based user interface.

DREAMpy is proprietary software, distributed by IFPRI, and is not included in
or required by CREAMpy. Download from: https://www.ifpri.org/project/dream

### ANP — the original textbook algorithm

The formulas in CREAMpy are implemented directly from the **Alston-Norton-Pardey
(ANP 1995) Ch. 4–5** derivation. The class name `DREAMClosedEconomyModel` reflects
this lineage; `ANPModel` is retained as
an alias for backward compatibility.

### How CREAMpy was built

CREAMpy was developed by:

1. **Deriving the model from first principles** using ANP (1995) Ch. 4–5 as
   the primary source. The welfare equations, surplus shape factor Z, and
   second-order correction term were implemented directly from the textbook.

2. **Reading the IFPRI DREAM manual** (Wood et al. 2001) to confirm parameter
   conventions — sign of η, K vs J shift notation, and the adoption curve
   interface.

3. **A cross-validation harness for DREAMpy v2.2.3** with four canonical test
   vectors across single-year, multi-year, symmetric, and asymmetric elasticity
   cases. (Earlier versions of this README reported divergence < 0.5 %; no run
   output backs that figure, so it is withdrawn.)

4. **Validating analytically** against 9 closed-form test cases whose expected
   values can be computed by hand. All 9 pass to float precision.

### Similarities with DREAMpy

| Feature | DREAMpy | CREAMpy |
|---------|---------|---------|
| Closed-economy K-shift welfare | ✓ | ✓ |
| Horizontal (J) shift via j → k conversion | ✓ | ✓ (since v2.0.0) |
| Second-order correction on the realised shift K·A_t | ✓ | ✓ (since v2.0.0) |
| Discount to base year | ✓ | ✓ |
| Producer/consumer surplus split | ✓ | ✓ |
| Adoption time series input | ✓ | ✓ |

### Differences from DREAMpy

| Feature | DREAMpy | CREAMpy |
|---------|---------|---------|
| Distribution | Windows .exe + Excel | Pure Python library |
| Interface | Excel workbook | Python API + CLI |
| Multi-commodity / open economy | ✓ | Not implemented |
| Spill-in / spill-out | ✓ | Not implemented |
| Probability of technical success | Applied inside the tool | Caller's responsibility |
| Dependencies | Bundled Python runtime | Zero runtime dependencies |
| License | IFPRI proprietary | MIT |

CREAMpy covers only the closed-economy, single-commodity case.
For open-economy, multi-commodity, or spill scenarios, use DREAMpy.

### Note on probability of technical success (ptrs)

DREAMpy provides an internal mechanism for risk-adjusting the adoption curve
by a probability-of-technical-success factor. CREAMpy does **not** apply ptrs
internally — if risk adjustment is needed, multiply the adoption fractions
before passing them in. This design keeps the model core free of hidden
multipliers and avoids double-counting risk when the adoption curve is already
risk-adjusted upstream.

Scaling adoption by ptrs follows DREAM, which folds the probability of success
into the shift (k^MAX = c·p·A^MAX, manual eq. 4). Because the second-order
term is quadratic in the realised shift, W(ptrs·A) is slightly below
ptrs·W(A), the expected welfare if success were an all-or-nothing event; the
gap is 0.5·Z·K²·A²·ptrs·(1 − ptrs)·P0·Q0 per year.

---

## Network-effects platform model

For investments where a supply-side network must reach critical mass before
end-user adoption can take off — digital infrastructure, data-sharing
platforms, payment rails — use `NetworkPlatformModel`.

```python
from creampy.adoption.network_platform import NetworkPlatformModel, NetworkPlatformParams
from creampy import ModelParams, ClosedEconomy

platform = NetworkPlatformParams(
    p_p=0.02, q_p=0.30, M_p=50.0,        # provider Bass: 50 addressable NMHS
    sigma=0.10,                            # cross-side spillover coefficient
    lambda_q=5.0,                          # quality saturation rate
    S_crit=0.20,                           # 20% provider coverage needed before farmers adopt
    p_f=0.005, q_f=0.35,                   # farmer Bass coefficients
    M_f_max=5_000_000.0, ptrs=0.85,        # 5M farmers, 85% success probability
    t0=2025, years=list(range(2025, 2046)),
)
result = NetworkPlatformModel(platform).run()
print(f"Critical mass year: {result.crit_mass_year}")
print(f"Peak farmer recruitment: {result.peak_year}")

# Feed adoption schedule into welfare model
welfare = ClosedEconomy(ModelParams(
    K=0.08, epsilon=0.5, eta=-0.5, P0=200.0, Q0=5_000_000.0,
    years=result.years, adoption_fracs=result.adoption_fracs,
    discount_rate=0.05, base_year=2025,
)).run()
print(f"NPV welfare: USD {welfare.npv_W:,.0f}")
```

The seven-equation coupled system and full parameter descriptions are in
[`src/creampy/adoption/network_platform.py`](src/creampy/adoption/network_platform.py).

### Evaluating against real data

The harness in `eval/eval_network_platform.py` runs 9 analytical tests and
calibrates to M-Pesa Kenya (2007–2020) as the best available LMIC two-sided
platform dataset. Optionally accepts a real GSMA Global Mobile Money Excel file.

```bash
# Analytical tests + M-Pesa calibration:
python eval/eval_network_platform.py --calibrate --report report.md

# With real GSMA data (download from gsma.com):
.\eval\eval_network_platform.ps1 -GsmaFile "path\to\GSMA_MobileMoney.xlsx"
```

---

## API reference

### `ModelParams`

| Field | Type | Description |
|-------|------|-------------|
| `K` | float | Supply shift coefficient, ∈ [0, 1] |
| `epsilon` | float | Supply elasticity (positive) |
| `eta` | float | Demand elasticity (negative) |
| `P0` | float | Baseline producer price (any currency/unit) |
| `Q0` | float | Baseline production quantity (matching unit) |
| `years` | list[int] | Projection years |
| `adoption_fracs` | list[float] | Adoption fraction per year, ∈ [0, 1] |
| `discount_rate` | float | Annual discount rate (default 0.05) |
| `base_year` | int | Discounting anchor year (default 2024) |
| `scenario` | str | Label for the run_uid (default "central") |
| `shift_type` | str | `"K"` (default): `K` is a vertical shift; `"J"`: `K` holds a horizontal shift J, converted to J/ε |
| `price_growth` | float | Annual real price growth (default 0.0) |
| `qty_growth` | float | Annual quantity growth (default 0.0) |

### `ModelResult`

| Field | Type | Description |
|-------|------|-------------|
| `npv_W` | float | NPV of total welfare (PS + CS) |
| `npv_PS` | float | NPV of producer surplus |
| `npv_CS` | float | NPV of consumer surplus |
| `year_results` | list[YearResult] | Per-year flows (undiscounted) |
| `run_uid` | str | Run identifier; contains the CREAMpy version |
| `model_version` | str | `creampy.__version__` that produced the run (since v2.0.0) |
| `affected_by_known_issues` | bool (property) | True if `model_version` is in `creampy.AFFECTED_VERSIONS` |
| `vintage` | str | ISO date of the run |

### `ClosedEconomy`

```python
model  = ClosedEconomy(params: ModelParams)
result = model.run() -> ModelResult
```

### `NetworkPlatformModel`

```python
from creampy.adoption.network_platform import NetworkPlatformModel, NetworkPlatformParams

result = NetworkPlatformModel(params: NetworkPlatformParams).run()
# -> NetworkPlatformResult
#    .adoption_fracs  : risk-adjusted farmer adoption (pass to ModelParams)
#    .provider_coverage: installed base fraction S(t) per year
#    .crit_mass_year  : first year S(t) >= S_crit (None if never reached)
#    .peak_year       : year of highest new farmer recruitment
```

### `k_from_yield_gain`

```python
K = k_from_yield_gain(yield_gain_fraction, epsilon, cost_change_fraction=0.0,
                      *, convention="dream") -> float
# k_from_yield_gain(0.42, 1.0)                         -> 0.42    (DREAM j→k)
# k_from_yield_gain(0.20, 1.0, 0.05)                   -> 0.1583
# k_from_yield_gain(0.42, 1.0, convention="unit_cost") -> 0.2958  (v1.0.0 value)
```

`epsilon` has no default, so v1.0.0-style one-argument calls raise
`TypeError` rather than silently returning a different number.

### `BassParams.imitation_basis`

`"eventual_adopters"` (default): imitation term q·A(t−1)/ceiling, the
textbook Bass form. `"total_population"`: q·A(t−1), the v1.0.0 imitation term.
It restores the v1.0.0 adoption path for constant or rising ceilings, not the
other v1.0.0 behaviour listed under Known issues.

---

## References

Alston, J.M., Norton, G.W. & Pardey, P.G. (1995). *Science Under Scarcity:
Principles and Practice for Agricultural Research Evaluation and Priority
Setting*. Cornell University Press. Chapters 4–5.

Bass, F.M. (1969). A new product growth for model consumer durables.
*Management Science* 15(5): 215–227. https://doi.org/10.1287/mnsc.15.5.215

Wood, S., You, L. & Baitx, W. (2001). *DREAM User Manual* (DREAM Version 3).
International Food Policy Research Institute, Washington DC, January 2001.
https://hdl.handle.net/10568/155755

Falck-Zepeda, J.B., Hareau, G., Gruere, G., Sengupta, D. & Moyo, S. (2019).
IFPRI Discussion Paper 1896.

Falck-Zepeda, J.B. et al. (2020). IFPRI Discussion Papers 1911, 1926.

Falck-Zepeda, J.B. et al. (2022). IFPRI Discussion Paper 2107.

---

## License

MIT — see `LICENSE`.
