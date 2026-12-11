"""
CREAMpy — Crops Research EvaluAtion for Management, Python edition
==================================================================

Python implementation of the DREAM Closed Economy partial-equilibrium surplus
model. Computes research-induced welfare gains (producer surplus ΔPS, consumer
surplus ΔCS) for a single commodity market under a research-induced supply shift.

Canonical references
--------------------
  Alston, J.M., Norton, G.W. & Pardey, P.G. (1995). Science Under Scarcity.
    Cornell University Press. Ch. 4–5.

  Wood, S., You, L. & Baitx, W. (2001). DREAM User Manual (DREAM Version 3).
    International Food Policy Research Institute (IFPRI), Washington DC,
    January 2001. https://hdl.handle.net/10568/155755

  Falck-Zepeda, J.B. et al. (2019–2022). IFPRI Discussion Papers
    1896, 1911, 1926, 2107.

Model summary
-------------
The research-induced supply shift is a parallel shift of a linear supply
curve. It can be given in either direction:

  K-shift  (vertical, price direction — default)
    Supply curve shifts DOWN by K (proportion of price): a unit cost
    reduction.

  J-shift  (horizontal, quantity direction)
    Supply curve shifts RIGHT by J (proportion of base quantity). For a
    linear supply curve with elasticity ε a parallel horizontal shift J is
    the SAME curve as a parallel vertical shift K = J / ε (ANP 1995 Ch. 5;
    DREAM manual's "j --> k" conversion). The J input is therefore converted
    to K = J / ε and the welfare partition is the K-shift partition. (Before
    v2.0.0 the J option kept K = J and swapped the PS/CS shares; that has no
    basis in ANP or DREAM and was removed — see "Known issues" in README.)

  Partition (both directions):
    ps_share = |η| / (ε + |η|)
    cs_share = ε   / (ε + |η|)

Core equations (ANP 1995, Ch. 4 — linear curves, parallel shift)
----------------------------------------------------------------
  K_t        = K · A_t            realised shift in year t (DREAM manual p. 46:
                                  k_t follows the adoption profile up to
                                  k^MAX = c·p·A^MAX, eq. 4)
  denom      = ε − η              (> 0, since η < 0)
  Zs         = ε · |η| / denom    surplus shape factor (ANP's Z = K_t · Zs / |η|)
  correction = 1 + 0.5 · K_t · Zs second-order (triangle) term

  ΔPS_t = K_t · P0_t · Q0_t · ps_share · correction
  ΔCS_t = K_t · P0_t · Q0_t · cs_share · correction
  ΔW_t  = ΔPS_t + ΔCS_t          = K_t · P0_t · Q0_t · correction

  NPV_x = Σ_t [ ΔX_t / (1 + r)^(t − base_year) ]   x ∈ {PS, CS, W}

  "NPV" is the present value of GROSS benefits: there is no research-cost
  stream. There is no research lag or depreciation of the shift; build all
  timing into adoption_fracs.

where A_t is the adoption fraction at time t (supplied by the caller). These
are exact for linear supply and demand with a parallel shift. (Before v2.0.0
the correction used the full K instead of K_t, overstating the second-order
term whenever A_t < 1.)

Usage
-----
  from creampy import ClosedEconomy, ModelParams

  params = ModelParams(
      K              = 0.15,       # supply shift (proportion of price)
      epsilon        = 0.5,        # supply elasticity (positive)
      eta            = -0.5,       # demand elasticity (negative)
      P0             = 200.0,      # base producer price (USD/tonne)
      Q0             = 1_000_000.0,# base quantity (tonnes)
      years          = list(range(2025, 2040)),
      adoption_fracs = [min(1.0, i / 10) for i in range(1, 16)],
      discount_rate  = 0.05,
      base_year      = 2025,
  )
  result = ClosedEconomy(params).run()
  print(f"NPV welfare: USD {result.npv_W:,.0f}")

  # Validate against 9 closed-form analytical cases:
  python -m creampy --validate
"""

from __future__ import annotations

import dataclasses
import math

__version__ = "2.0.0"
__all__ = [
    "ModelParams", "YearResult", "ModelResult", "ClosedEconomy",
    "k_from_yield_gain", "AFFECTED_VERSIONS",
]

#: Versions with the defects listed under "Known issues" in README.md
#: (Bass imitation basis, yield-to-K conversion, J-shift partition, second-
#: order term with partial adoption). Every commit from b4f371f to 8894a2b
#: (git tag v1.0.0) reports ``__version__ == "1.0.0"``.
AFFECTED_VERSIONS = ("1.0.0",)


# ── Helpers ───────────────────────────────────────────────────────────────────

def k_from_yield_gain(yield_gain_fraction: float,
                      epsilon: float,
                      cost_change_fraction: float = 0.0,
                      *,
                      convention: str = "dream") -> float:
    """Convert a proportional yield (and input-cost) change to a K-shift.

    convention="dream" (default) — the DREAM / Alston-Norton-Pardey j→k
    conversion (DREAM User Manual v3, Technology page; ANP 1995 Ch. 5):

        K = ΔY / ε − ΔC / (1 + ΔY)

    A yield gain ΔY is a horizontal supply shift J = ΔY; with supply
    elasticity ε it equals a vertical shift ΔY/ε. ΔC is the change in
    production cost per unit of base output divided by the price —
    equivalently the change in cost per hectare as a share of base revenue
    per hectare (+ = cost increase). It is NOT the percentage change in the
    input bill: a +10 % input bill when inputs are 40 % of revenue is
    ΔC = 0.04. (DREAM manual p. 33 import formula: cost change ÷ commodity
    price.) Pass the market's supply elasticity; DREAM's j→k dialog defaults
    ε to 1.0, which reduces the yield term to K = ΔY.

    The result can be negative (net adverse change) or above 1; ModelParams
    accepts only K in [0, 1].

    convention="unit_cost" — the unit-cost view: the same inputs produce
    (1 + ΔY) output at (1 + ΔC) cost, so unit cost falls by

        K = (ΔY − ΔC) / (1 + ΔY)        (= ΔY/(1+ΔY) when ΔC = 0)

    This ignores ε. It is what ``k_from_yield_gain(dy)`` returned in v1.0.0,
    where it was presented as the DREAM conversion; it is not.

    Examples: ΔY=0.42, ε=1 → 0.42 (dream) vs 0.2958 (unit_cost);
    ΔY=0.20, ΔC=0.05, ε=1 → 0.1583 (dream).

    ``epsilon`` is required (no default) so that v1.x one-argument calls
    fail loudly instead of silently changing meaning. ``epsilon`` is ignored
    for convention="unit_cost" but must still be passed (use the market ε).
    """
    for name, v in (("yield_gain_fraction", yield_gain_fraction),
                    ("epsilon", epsilon),
                    ("cost_change_fraction", cost_change_fraction)):
        if v is None or not math.isfinite(v):
            raise ValueError(f"{name} must be a finite number, got {v}")
    if yield_gain_fraction < 0:
        raise ValueError(f"yield_gain_fraction must be non-negative, got {yield_gain_fraction}")
    if epsilon <= 0:
        raise ValueError(f"epsilon must be positive, got {epsilon}")
    if cost_change_fraction <= -1.0:
        raise ValueError(f"cost_change_fraction must be > -1, got {cost_change_fraction}")
    dy, dc = yield_gain_fraction, cost_change_fraction
    if convention == "dream":
        return dy / epsilon - dc / (1.0 + dy)
    if convention == "unit_cost":
        return (dy - dc) / (1.0 + dy)
    raise ValueError(f"convention must be 'dream' or 'unit_cost', got {convention!r}")


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclasses.dataclass
class ModelParams:
    """Inputs to one model run.

    Parameters
    ----------
    K : float
        Supply shift at full adoption. With shift_type="K" (default) it is
        the vertical shift, a proportion of price, in [0, 1]. With
        shift_type="J" it is the horizontal shift J, a proportion of base
        quantity, converted internally to K = J / epsilon (which must be
        <= 1).
        For a yield/cost scenario use ``k_from_yield_gain(dy, epsilon, dc)``.
        For a cost-reduction scenario K = cost_saving_per_unit / base_price.
    epsilon : float
        Supply elasticity (positive, e.g. 0.5).
    eta : float
        Demand elasticity (negative, e.g. -0.5).
    P0 : float
        Baseline producer price (USD/tonne or any consistent currency/unit).
    Q0 : float
        Baseline production quantity (tonnes or consistent unit).
    years : list of int
        Projection years. Length must equal len(adoption_fracs).
    adoption_fracs : list of float
        Adoption fraction in [0, 1] for each year. Caller is responsible for
        any risk adjustment (e.g. multiplying by a probability-of-technical-
        success factor before passing in).
    discount_rate : float
        Annual discount rate (default 0.05 = 5 %).
    base_year : int
        Discounting anchor year (default 2025). A flow in ``base_year`` has
        pv_factor = 1.0; flows before ``base_year`` have pv_factor > 1.
        Must not exceed ``min(years)`` for results to be meaningful.
    scenario : str
        Label attached to the run_uid (default "central").
    shift_type : str
        "K": ``K`` is a vertical (price-direction) shift (default).
        "J": ``K`` holds a horizontal (quantity-direction) shift J, converted
        to K = J / epsilon. The PS/CS partition is the same for both.
    price_growth : float
        Annual real price growth rate (default 0.0 = constant real price).
    qty_growth : float
        Annual production quantity growth rate (default 0.0 = constant base).
    """
    K:              float
    epsilon:        float
    eta:            float
    P0:             float
    Q0:             float
    years:          list[int]   = dataclasses.field(default_factory=list)
    adoption_fracs: list[float] = dataclasses.field(default_factory=list)
    discount_rate:  float = 0.05
    base_year:      int   = 2025
    scenario:       str   = "central"
    shift_type:     str   = "K"
    price_growth:   float = 0.0
    qty_growth:     float = 0.0


@dataclasses.dataclass
class YearResult:
    """Undiscounted welfare flows for a single projection year.

    All monetary values (dPS, dCS, dW) are in the same currency/unit as P0·Q0
    and are *undiscounted*. Multiply by ``pv_factor`` to get the present value
    contribution to NPV.
    """
    year:      int
    adoption:  float    # adoption fraction in this year (0–1, as supplied)
    P0_t:      float    # price in year t: P0 * (1 + price_growth)^(t - base_year)
    Q0_t:      float    # quantity in year t: Q0 * (1 + qty_growth)^(t - base_year)
    dPS:       float    # producer surplus gain in year t (undiscounted)
    dCS:       float    # consumer surplus gain in year t (undiscounted)
    dW:        float    # total welfare gain = dPS + dCS (undiscounted)
    pv_factor: float    # discount factor: 1 / (1 + r)^(t - base_year)


@dataclasses.dataclass
class ModelResult:
    """Full model output for one run.

    ``npv_W = npv_PS + npv_CS`` holds exactly (to float precision).
    """
    params:       ModelParams
    year_results: list[YearResult]
    npv_PS:       float
    npv_CS:       float
    npv_W:        float
    run_uid:      str
    vintage:      str   # ISO date string (YYYY-MM-DD) when the run was executed
    model_version: str = __version__   # creampy.__version__ that produced the run

    @property
    def affected_by_known_issues(self) -> bool:
        """True if this result came from a version listed in AFFECTED_VERSIONS."""
        return self.model_version in AFFECTED_VERSIONS


# ── Core model ────────────────────────────────────────────────────────────────

class ClosedEconomy:
    """DREAM Closed Economy partial-equilibrium surplus model.

    Instantiate with a ``ModelParams`` object and call ``.run()`` to get a
    ``ModelResult``. The instance is stateless — the same object can be
    reused with different inputs by calling ``ClosedEconomy(new_params).run()``.
    """

    def __init__(self, params: ModelParams) -> None:
        self.p = params
        self._validate()

    # ── Validation ────────────────────────────────────────────────────────────

    def _validate(self) -> None:
        p = self.p
        for name in ("K", "epsilon", "eta", "P0", "Q0", "discount_rate",
                     "price_growth", "qty_growth"):
            v = getattr(p, name)
            if not math.isfinite(v):
                raise ValueError(f"{name} must be a finite number, got {v}")
        if any(not math.isfinite(a) for a in p.adoption_fracs):
            raise ValueError("All adoption_fracs must be finite numbers")
        if p.epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {p.epsilon}")
        if p.eta >= 0:
            raise ValueError(f"eta must be negative, got {p.eta}")
        if p.shift_type != "J" and not (0.0 <= p.K <= 1.0):
            raise ValueError(f"K must be in [0, 1], got {p.K}")
        if p.shift_type == "J" and p.K < 0.0:
            raise ValueError(f"J must be non-negative, got {p.K}")
        if p.P0 <= 0:
            raise ValueError(f"P0 must be positive, got {p.P0}")
        if p.Q0 <= 0:
            raise ValueError(f"Q0 must be positive, got {p.Q0}")
        if len(p.years) != len(p.adoption_fracs):
            raise ValueError(
                f"years ({len(p.years)}) and adoption_fracs ({len(p.adoption_fracs)}) "
                "must have the same length"
            )
        if any(not (0.0 <= a <= 1.0) for a in p.adoption_fracs):
            raise ValueError("All adoption_fracs must be in [0, 1]")
        if not (0.0 <= p.discount_rate < 1.0):
            raise ValueError(
                f"discount_rate must be in [0, 1), got {p.discount_rate}. "
                "Use 0.0 for an undiscounted (summed) result."
            )
        if p.shift_type not in ("K", "J"):
            raise ValueError(f"shift_type must be 'K' or 'J', got {p.shift_type!r}")
        if p.shift_type == "J" and p.K / p.epsilon > 1.0:
            raise ValueError(
                f"J-shift {p.K} with epsilon {p.epsilon} gives K = J/epsilon = "
                f"{p.K / p.epsilon:.4g} > 1"
            )

    # ── Per-year surplus ──────────────────────────────────────────────────────

    @staticmethod
    def vertical_shift(K: float, epsilon: float, shift_type: str) -> float:
        """Vertical (price-direction) shift for a K or J input.

        A parallel horizontal shift J of a linear supply curve with
        elasticity ε is the same curve as a vertical shift K = J/ε.
        """
        if shift_type == "J":
            return K / epsilon
        return K

    @staticmethod
    def _welfare(K: float, epsilon: float, eta: float,
                 P0_t: float, Q0_t: float, adoption: float,
                 shift_type: str) -> tuple[float, float, float]:
        """Return (ΔPS, ΔCS, ΔW) for a single year.

        ANP (1995) Ch. 4-5, linear curves, parallel shift (exact):

          K_t        = K_vertical · adoption
          ps_share   = |η|/(ε+|η|);  cs_share = ε/(ε+|η|)   (K and J alike)
          correction = 1 + 0.5 · K_t · ε|η|/(ε+|η|)
        """
        if K == 0.0 or adoption == 0.0:
            return 0.0, 0.0, 0.0

        eta_abs = -eta                          # |η|, positive
        denom   = epsilon + eta_abs             # = ε − η > 0
        Z       = epsilon * eta_abs / denom     # surplus shape factor

        ps_share = eta_abs / denom
        cs_share = epsilon / denom

        K_t = ClosedEconomy.vertical_shift(K, epsilon, shift_type) * adoption
        correction = 1.0 + 0.5 * K_t * Z
        base = K_t * P0_t * Q0_t

        dPS = base * ps_share * correction
        dCS = base * cs_share * correction
        dW  = dPS + dCS
        return dPS, dCS, dW

    # ── Full projection run ───────────────────────────────────────────────────

    def run(self) -> ModelResult:
        """Execute the model across all years and return a ``ModelResult``."""
        from datetime import date

        p = self.p
        year_results: list[YearResult] = []

        for yr, adpt in zip(p.years, p.adoption_fracs):
            lag  = yr - p.base_year
            P0_t = p.P0 * (1.0 + p.price_growth) ** lag
            Q0_t = p.Q0 * (1.0 + p.qty_growth)   ** lag
            pv   = 1.0  / (1.0 + p.discount_rate) ** lag

            dPS, dCS, dW = self._welfare(
                p.K, p.epsilon, p.eta, P0_t, Q0_t, adpt, p.shift_type
            )
            year_results.append(YearResult(
                year=yr, adoption=adpt, P0_t=P0_t, Q0_t=Q0_t,
                dPS=dPS, dCS=dCS, dW=dW, pv_factor=pv,
            ))

        npv_PS = sum(r.dPS * r.pv_factor for r in year_results)
        npv_CS = sum(r.dCS * r.pv_factor for r in year_results)
        npv_W  = npv_PS + npv_CS

        vintage = date.today().isoformat()
        run_uid = f"dream_closed_economy__{p.scenario}__{__version__}__{vintage}"

        return ModelResult(
            params=p, year_results=year_results,
            npv_PS=npv_PS, npv_CS=npv_CS, npv_W=npv_W,
            run_uid=run_uid, vintage=vintage, model_version=__version__,
        )
