"""CLI regression tests (review of v2.0.0: --yield-gain with --shift-type J)."""

from __future__ import annotations

import json

import pytest

import creampy
from creampy.__main__ import main
from creampy.adoption import SeirModel, SeirParams

ONE_YEAR = ["--epsilon", "0.5", "--eta", "-0.5", "--price", "100", "--qty", "1000",
            "--start-year", "2025", "--end-year", "2025", "--ramp-years", "1",
            "--base-year", "2025"]


def _npv(tmp_path, *extra):
    out = tmp_path / "r.json"
    assert main([*ONE_YEAR, *extra, "--out-json", str(out)]) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def test_yield_gain_with_j_is_rejected(capsys):
    assert main([*ONE_YEAR, "--yield-gain", "0.10", "--shift-type", "J"]) == 2
    assert "ERROR:" in capsys.readouterr().err


def test_yield_gain_with_j_large_is_an_error_not_a_traceback(capsys):
    assert main([*ONE_YEAR, "--yield-gain", "0.30", "--shift-type", "J"]) == 2
    assert "ERROR:" in capsys.readouterr().err


def test_yield_gain_matches_equivalent_k_and_j(tmp_path):
    # dY=0.10 at eps=0.5 -> K=0.20; same as --k 0.20 and as --k 0.10 --shift-type J.
    y = _npv(tmp_path, "--yield-gain", "0.10")
    k = _npv(tmp_path, "--k", "0.20")
    j = _npv(tmp_path, "--k", "0.10", "--shift-type", "J")
    assert y["npv_W"] == pytest.approx(20_500.0, rel=1e-12)
    assert k["npv_W"] == pytest.approx(y["npv_W"], rel=1e-12)
    assert j["npv_W"] == pytest.approx(y["npv_W"], rel=1e-12)
    assert y["model_version"] == creampy.__version__


def test_out_of_range_k_is_an_error(capsys):
    assert main([*ONE_YEAR, "--yield-gain", "0.80"]) == 2   # K = 1.6 > 1
    assert "ERROR:" in capsys.readouterr().err


def test_seir_result_records_model_version():
    r = SeirModel(SeirParams(beta=8.0, sigma=18.0, gamma=10.0, initial_prevalence=0.08,
                             coverage_target=0.70, coverage_ramp_years=6, waning_rate=0.85,
                             t0=2025, years=[2025, 2026], ptrs=1.0)).run()
    assert r.model_version == creampy.__version__
