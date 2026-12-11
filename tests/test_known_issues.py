"""
Regression tests for the v1.0.0 defects fixed in v2.0.0 (README "Known issues").

  KI-1  Bass imitation basis: q * A/ceiling, not q * A.
  KI-2  Yield-to-K conversion: DREAM j->k, K = dY/eps - dC/(1+dY).
  KI-3  J-shift: a parallel horizontal shift J equals a vertical shift
        K = J/eps with the same PS/CS partition (no share swap).
  KI-4  Citation: DREAM manual is Wood, You & Baitx (2001), not
        "Wood, Maredia & Pardey".
  KI-5  Second-order term uses the realised shift K*A_t, not K.
  KI-6  NetworkPlatformModel: Q / lambda_q do not affect adoption; documented
        degenerate cases now hold; new_farmers capped.
  KI-7  Bass: new_frac capped; a falling ceiling_series does not erase
        adoption; continuous_peak_offset consistent with the imitation basis.

Expected values come from closed forms or from exact areas under linear
supply and demand curves computed here independently of the model code.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

import creampy
from creampy import AFFECTED_VERSIONS, ClosedEconomy, ModelParams, k_from_yield_gain
from creampy.adoption import BassModel, BassParams
from creampy.adoption.network_platform import NetworkPlatformModel, NetworkPlatformParams
from creampy.adoption.pipeline import TwoStageBassParams, TwoStagePipeline, to_dreampy_csv

ROOT = Path(__file__).resolve().parent.parent


# ── Exact linear-curve geometry (independent of creampy) ──────────────────────

def _exact_vertical(k: float, eps: float, eta_abs: float, P0: float, Q0: float):
    """Exact (dCS, dPS) for a parallel DOWNWARD supply shift of k*P0."""
    b = eps * Q0 / P0            # dQs/dP
    d = eta_abs * Q0 / P0        # -dQd/dP
    P1 = P0 - b * k * P0 / (b + d)
    Q1 = Q0 - d * (P1 - P0)
    dCS = (P0 - P1) * (Q0 + Q1) / 2.0
    dPS = (P1 + k * P0 - P0) * (Q0 + Q1) / 2.0
    return dCS, dPS


def _exact_horizontal(J: float, eps: float, eta_abs: float, P0: float, Q0: float):
    """Exact (dCS, dPS) for a parallel RIGHTWARD supply shift of J*Q0.

    New supply: Qs1(P) = Q0*(1+J) + b*(P - P0) = Qs0(P + J*Q0/b).
    """
    b = eps * Q0 / P0
    d = eta_abs * Q0 / P0
    P1 = P0 - J * Q0 / (b + d)
    Q1 = Q0 - d * (P1 - P0)
    dCS = (P0 - P1) * (Q0 + Q1) / 2.0
    # dPS = integral of Qs0 from P0 to P1 + J*Q0/b (supply is linear)
    upper = P1 + J * Q0 / b
    dPS = (upper - P0) * (Q0 + Q1) / 2.0
    return dCS, dPS


# ── KI-1: Bass imitation basis ────────────────────────────────────────────────

# Worked check, p=0.03, q=0.38, A_max=0.65 (inputs invented for the check).
_SPEC_T = [1, 2, 3, 5, 8, 10]
_SPEC_TEXTBOOK = [0.0195, 0.0456, 0.0798, 0.1774, 0.3823, 0.5087]
_SPEC_V1 = [0.0195, 0.0431, 0.0712, 0.1423, 0.2809, 0.3811]
_SPEC_CONTINUOUS = [0.0232, 0.0553, 0.0978, 0.2153, 0.4236, 0.5283]


def _bass(basis: str, ceiling: float = 0.65, p: float = 0.03, q: float = 0.38):
    par = BassParams(p=p, q=q, ceiling=ceiling, ptrs=1.0, t0=1,
                     years=list(range(1, 11)), imitation_basis=basis)
    return BassModel(par).run().cumulative_fracs


def test_ki1_bass_default_matches_textbook_table():
    got = _bass("eventual_adopters")
    for t, want in zip(_SPEC_T, _SPEC_TEXTBOOK):
        assert round(got[t - 1], 4) == want, f"t={t}"


def test_ki1_legacy_basis_reproduces_v1_adoption_path_constant_ceiling():
    """Scope: cumulative adoption with a constant ceiling only. The legacy basis
    does not restore v1 new_frac capping, peak offset or falling-ceiling resets."""
    got = _bass("total_population")
    for t, want in zip(_SPEC_T, _SPEC_V1):
        assert round(got[t - 1], 4) == want, f"t={t}"


def test_ki1_default_is_eventual_adopters():
    assert BassParams(p=0.01, q=0.3, ceiling=0.5, t0=1, years=[1]).imitation_basis \
        == "eventual_adopters"


def test_ki1_continuous_reference_values():
    """The continuous Bass closed form gives the table's reference row."""
    p, q, m = 0.03, 0.38, 0.65
    for t, want in zip(_SPEC_T, _SPEC_CONTINUOUS):
        e = math.exp(-(p + q) * t)
        assert round(m * (1 - e) / (1 + (q / p) * e), 4) == want


def test_ki1_shape_independent_of_ceiling():
    """Textbook Bass: A(t)/ceiling does not depend on the ceiling."""
    full = _bass("eventual_adopters", ceiling=1.0)
    low = _bass("eventual_adopters", ceiling=0.4)
    for a, b in zip(full, low):
        assert b / 0.4 == pytest.approx(a, rel=1e-12)


def test_ki1_legacy_slows_with_low_ceiling():
    """v1.0.0 basis is slower than textbook whenever ceiling < 1."""
    assert _bass("total_population")[9] < _bass("eventual_adopters")[9]


def test_ki1_bases_agree_when_ceiling_is_one():
    assert _bass("total_population", ceiling=1.0) == pytest.approx(
        _bass("eventual_adopters", ceiling=1.0), rel=1e-12)


def test_ki1_legacy_equals_textbook_with_q_times_ceiling():
    """v1.0.0 form == textbook form with q replaced by q*ceiling."""
    m = 0.5
    old = _bass("total_population", ceiling=m, p=0.01, q=0.40)
    new_qm = _bass("eventual_adopters", ceiling=m, p=0.01, q=0.40 * m)
    assert old == pytest.approx(new_qm, rel=1e-12)


def test_ki1_half_ceiling_year():
    """p=0.01, q=0.4, ceiling 0.5: half the ceiling reached in year 11 (v1.0.0: 16)."""
    def year_to_half(basis):
        par = BassParams(p=0.01, q=0.40, ceiling=0.5, t0=1, years=list(range(1, 31)),
                         imitation_basis=basis)
        return next(i + 1 for i, a in enumerate(BassModel(par).run().cumulative_fracs)
                    if a >= 0.25)
    assert year_to_half("eventual_adopters") == 11
    assert year_to_half("total_population") == 16


def test_ki1_invalid_basis_raises():
    with pytest.raises(ValueError, match="imitation_basis"):
        BassModel(BassParams(p=0.01, q=0.3, ceiling=0.5, t0=1, years=[1],
                             imitation_basis="dreampy"))


def test_ki1_two_stage_passes_basis_through():
    kw = dict(p_int=0.02, q_int=0.35, ceiling_int=0.6, p_con=0.01, q_con=0.3,
              ceiling_con=0.75, t0=2025, years=list(range(2025, 2041)))
    s1_new, s2_new = TwoStagePipeline(TwoStageBassParams(**kw)).run_stages()
    s1_old, s2_old = TwoStagePipeline(
        TwoStageBassParams(**kw, imitation_basis="total_population")).run_stages()
    assert s1_new.params.imitation_basis == "eventual_adopters"
    assert s2_old.params.imitation_basis == "total_population"
    assert s1_new.cumulative_fracs[-1] > s1_old.cumulative_fracs[-1]


# ── KI-2: yield/cost to K ─────────────────────────────────────────────────────

def test_ki2_dream_jk_eps1():
    assert k_from_yield_gain(0.42, 1.0) == pytest.approx(0.42, rel=1e-12)


def test_ki2_unit_cost_view_is_v1_value():
    assert k_from_yield_gain(0.42, 1.0, convention="unit_cost") == pytest.approx(
        0.42 / 1.42, rel=1e-12)
    assert round(k_from_yield_gain(0.42, 1.0, convention="unit_cost"), 3) == 0.296


def test_ki2_dream_with_cost_change():
    # K = 0.20/1 - 0.05/1.20 = 0.158333...
    assert k_from_yield_gain(0.20, 1.0, 0.05) == pytest.approx(0.20 - 0.05 / 1.20, rel=1e-12)
    assert round(k_from_yield_gain(0.20, 1.0, 0.05), 4) == 0.1583


def test_ki2_dream_divides_by_epsilon():
    assert k_from_yield_gain(0.10, 0.5) == pytest.approx(0.20, rel=1e-12)


def test_ki2_one_argument_call_fails_loudly():
    """v1.x callers must choose a convention; no silent change of meaning."""
    with pytest.raises(TypeError):
        k_from_yield_gain(0.15)  # type: ignore[call-arg]


def test_ki2_bad_convention_raises():
    with pytest.raises(ValueError, match="convention"):
        k_from_yield_gain(0.1, 1.0, convention="dreampy")


# ── KI-3: J-shift ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("J,eps,eta_abs", [(0.05, 0.5, 0.2), (0.10, 1.0, 0.5),
                                           (0.08, 0.8, 1.5)])
def test_ki3_jshift_matches_exact_horizontal_geometry(J, eps, eta_abs):
    P0, Q0 = 100.0, 1e6
    dCS, dPS = _exact_horizontal(J, eps, eta_abs, P0, Q0)
    mPS, mCS, mW = ClosedEconomy._welfare(J, eps, -eta_abs, P0, Q0, 1.0, "J")
    assert mCS == pytest.approx(dCS, rel=1e-12)
    assert mPS == pytest.approx(dPS, rel=1e-12)


def test_ki3_jshift_equals_kshift_over_eps():
    j = ClosedEconomy._welfare(0.05, 0.5, -0.2, 100.0, 1e6, 1.0, "J")
    k = ClosedEconomy._welfare(0.10, 0.5, -0.2, 100.0, 1e6, 1.0, "K")
    assert j == pytest.approx(k, rel=1e-12)


def test_ki3_jshift_partition_not_swapped():
    dPS, dCS, _ = ClosedEconomy._welfare(0.005, 0.5, -0.2, 100.0, 1e6, 1.0, "J")
    assert dPS / dCS == pytest.approx(0.2 / 0.5, rel=1e-12)


def test_ki3_jshift_over_one_rejected():
    with pytest.raises(ValueError, match="J/epsilon"):
        ClosedEconomy(ModelParams(K=0.6, epsilon=0.5, eta=-0.5, P0=1, Q0=1,
                                  years=[2025], adoption_fracs=[1.0], shift_type="J"))


# ── KI-5: realised shift in the second-order term ─────────────────────────────

@pytest.mark.parametrize("A", [0.1, 0.35, 1.0])
def test_ki5_partial_adoption_matches_exact_geometry(A):
    K, eps, eta_abs, P0, Q0 = 0.15, 0.5, 0.5, 200.0, 1e6
    dCS, dPS = _exact_vertical(K * A, eps, eta_abs, P0, Q0)
    mPS, mCS, _ = ClosedEconomy._welfare(K, eps, -eta_abs, P0, Q0, A, "K")
    assert mCS == pytest.approx(dCS, rel=1e-12)
    assert mPS == pytest.approx(dPS, rel=1e-12)


def test_ki5_worked_check_full_adoption():
    # K=0.10, eps=1.0, |eta|=0.5, P0=100, Q0=1000: dCS 6,777.8, dPS 3,388.9
    dPS, dCS, dW = ClosedEconomy._welfare(0.10, 1.0, -0.5, 100.0, 1000.0, 1.0, "K")
    assert round(dCS, 1) == 6777.8
    assert round(dPS, 1) == 3388.9
    assert round(dW, 1) == 10166.7


def test_ki5_worked_check_npv():
    # A = 0, .1, .3, .5, .6 for t=0..4, r=0.10 -> dW_t and NPV 11,329.3
    r = ClosedEconomy(ModelParams(
        K=0.10, epsilon=1.0, eta=-0.5, P0=100.0, Q0=1000.0,
        years=[0, 1, 2, 3, 4], adoption_fracs=[0, 0.1, 0.3, 0.5, 0.6],
        discount_rate=0.10, base_year=0)).run()
    assert [round(y.dW, 2) for y in r.year_results] == [0.0, 1001.67, 3015.0, 5041.67, 6060.0]
    assert round(r.npv_W, 1) == 11329.3


# ── KI-6: network platform ───────────────────────────────────────────────────

def _np(**kw):
    base = dict(p_p=0.03, q_p=0.35, M_p=40.0, sigma=0.0, lambda_q=5.0, S_crit=0.0,
                p_f=0.01, q_f=0.40, M_f_max=2_000_000.0, t0=2025,
                years=list(range(2025, 2046)))
    base.update(kw)
    return NetworkPlatformModel(NetworkPlatformParams(**base)).run()


def test_ki6_lambda_does_not_change_adoption():
    a = _np(lambda_q=0.1, sigma=0.1, S_crit=0.2).adoption_fracs
    b = _np(lambda_q=50.0, sigma=0.1, S_crit=0.2).adoption_fracs
    assert a == b


def test_ki6_sigma0_scrit0_equals_two_stage_bass():
    """Documented degenerate case; fails with the v1.0.0 Bass basis."""
    r = _np()
    ts = TwoStageBassParams(p_int=0.03, q_int=0.35, ceiling_int=1.0, p_con=0.01, q_con=0.40,
                            ceiling_con=1.0, t0=2025, years=list(range(2025, 2046)))
    _, s2 = TwoStagePipeline(ts).run_stages()
    assert r.adoption_fracs == pytest.approx(s2.adoption_fracs, rel=1e-9, abs=1e-15)


def test_ki6_full_seed_equals_standard_bass():
    """σ=0, S_crit=0, N_p0=M_p: farmers follow standard Bass with ceiling 1."""
    r = _np(N_p0=40.0)
    b = BassModel(BassParams(p=0.01, q=0.40, ceiling=1.0, t0=2025,
                             years=list(range(2025, 2046)))).run()
    assert r.adoption_fracs == pytest.approx(b.adoption_fracs, rel=1e-12)


def test_ki6_A_f_is_a_count_and_new_farmers_capped():
    r = _np(p_f=0.9, q_f=0.9, N_p0=40.0)
    for y in r.year_results:
        assert y.A_f <= y.M_f_effective + 1e-6
        assert y.adoption_frac == pytest.approx(y.A_f / 2_000_000.0, rel=1e-12)
    prev = 0.0
    for y in r.year_results:
        assert y.new_farmers <= y.M_f_effective - prev + 1e-6
        prev = y.A_f


def test_ki6_sigma0_gated_equals_bass_on_gated_market():
    """σ=0, S_crit>0: farmer side is Bass on the gated market (S−S_crit)/(1−S_crit)."""
    r = _np(S_crit=0.3)
    gate = [max(0.0, (s - 0.3) / 0.7) for s in r.provider_coverage]
    b = BassModel(BassParams(p=0.01, q=0.40, ceiling=1.0, t0=2025,
                             years=list(range(2025, 2046)), ceiling_series=gate)).run()
    assert r.adoption_fracs == pytest.approx(b.adoption_fracs, rel=1e-9, abs=1e-15)
    assert r.year_results[0].A_f == 0.0


def test_ki6_never_crossed_gives_zero():
    r = _np(p_p=0.001, q_p=0.0, M_p=1000.0, S_crit=0.5, years=list(range(2025, 2030)))
    assert max(r.provider_coverage) < 0.5
    assert all(a == 0.0 for a in r.adoption_fracs)


def test_ki6_ptrs_scales_fraction():
    r1, r2 = _np(N_p0=40.0), _np(N_p0=40.0, ptrs=0.6)
    for a, b in zip(r1.year_results, r2.year_results):
        assert b.adoption_frac == pytest.approx(0.6 * a.A_f / 2_000_000.0, rel=1e-12)


# ── KI-7: Bass edge cases ─────────────────────────────────────────────────────

def test_ki7_new_frac_capped_at_remaining():
    r = BassModel(BassParams(p=0.9, q=0.9, ceiling=1.0, t0=1, years=[1, 2, 3])).run()
    prev = 0.0
    for y in r.year_results:
        assert y.new_frac <= 1.0 - prev + 1e-12
        assert y.cumul_frac == pytest.approx(prev + y.new_frac, rel=1e-12)
        prev = y.cumul_frac


def test_ki7_falling_ceiling_series_holds_adoption():
    years = [1, 2, 3, 4]
    r = BassModel(BassParams(p=0.3, q=0.5, ceiling=1.0, t0=1, years=years,
                             ceiling_series=[0.8, 0.8, 0.2, 0.2])).run()
    c = r.cumulative_fracs
    assert c[2] == c[1] and c[3] == c[1]     # no drop to 0.2
    assert r.year_results[2].new_frac == 0.0


def test_ki7_continuous_peak_offset_matches_basis():
    kw = dict(p=0.01, q=0.40, ceiling=0.5, t0=1, years=list(range(1, 40)))
    new = BassModel(BassParams(**kw)).run().continuous_peak_offset
    old = BassModel(BassParams(**kw, imitation_basis="total_population")).run()
    assert new == pytest.approx(math.log(40) / 0.41, rel=1e-12)
    assert old.continuous_peak_offset == pytest.approx(math.log(20) / 0.21, rel=1e-12)


# ── KI-4: citation ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("rel", ["CITATION.cff", "README.md", "src/creampy/model.py"])
def test_ki4_dream_manual_citation(rel):
    text = (ROOT / rel).read_text(encoding="utf-8")
    assert "Baitx" in text
    # The old author list may appear only inside the known-issues advisory.
    if rel != "README.md":
        assert "Maredia" not in text


# ── Non-finite inputs ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("args", [(float("nan"), 0.5), (0.1, float("inf")),
                                  (0.1, 0.5, float("nan")), (float("inf"), 1.0)])
def test_k_from_yield_gain_rejects_non_finite(args):
    with pytest.raises(ValueError, match="finite"):
        k_from_yield_gain(*args)


@pytest.mark.parametrize("field,val", [("epsilon", float("nan")), ("eta", float("-inf")),
                                       ("P0", float("inf")), ("K", float("nan"))])
def test_closed_economy_rejects_non_finite(field, val):
    kw = dict(K=0.1, epsilon=0.5, eta=-0.5, P0=1.0, Q0=1.0, years=[2025], adoption_fracs=[1.0])
    kw[field] = val
    with pytest.raises(ValueError, match="finite"):
        ClosedEconomy(ModelParams(**kw))


def test_closed_economy_rejects_nan_adoption():
    with pytest.raises(ValueError, match="finite"):
        ClosedEconomy(ModelParams(K=0.1, epsilon=0.5, eta=-0.5, P0=1, Q0=1,
                                  years=[2025], adoption_fracs=[float("nan")]))


def test_jshift_above_one_allowed_when_j_over_eps_le_one():
    r = ClosedEconomy(ModelParams(K=1.2, epsilon=2.0, eta=-0.5, P0=1, Q0=1,
                                  years=[2025], adoption_fracs=[1.0], shift_type="J")).run()
    k = ClosedEconomy(ModelParams(K=0.6, epsilon=2.0, eta=-0.5, P0=1, Q0=1,
                                  years=[2025], adoption_fracs=[1.0])).run()
    assert r.npv_W == pytest.approx(k.npv_W, rel=1e-12)


# ── Traceability ──────────────────────────────────────────────────────────────

def test_results_record_model_version(tmp_path):
    assert creampy.__version__ not in AFFECTED_VERSIONS
    assert "1.0.0" in AFFECTED_VERSIONS
    w = ClosedEconomy(ModelParams(K=0.1, epsilon=0.5, eta=-0.5, P0=1, Q0=1,
                                  years=[2025], adoption_fracs=[1.0])).run()
    assert w.model_version == creampy.__version__
    assert creampy.__version__ in w.run_uid
    assert w.affected_by_known_issues is False
    b = BassModel(BassParams(p=0.01, q=0.3, ceiling=0.5, t0=1, years=[1])).run()
    assert b.model_version == creampy.__version__
    assert _np().model_version == creampy.__version__
    out = tmp_path / "a.csv"
    to_dreampy_csv(b, str(out))
    assert f"model_version={creampy.__version__}" in out.read_text(encoding="utf-8")


def test_version_strings_agree():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f'version = "{creampy.__version__}"' in pyproject
    assert f"version: {creampy.__version__}" in cff
