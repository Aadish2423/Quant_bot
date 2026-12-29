"""Scoring tests for MetaAgent. Run from the project root: python -m pytest tests"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meta_agent import MetaAgent

WARMUP = 200


def make_meta() -> MetaAgent:
    return MetaAgent({
        "paper_capital": 100000.0,
        "strategy_pool": [],
        "scoring_weights": {"return": 0.4, "sharpe": 0.3, "win_rate": 0.2, "drawdown": 0.1},
        "backtesting": {"risk_free_rate": 0.04, "trading_days": 252},
    })


def report(ret=0.0, sharpe=0.0, win=0.5, dd=-0.1, years=1):
    return SimpleNamespace(total_return=ret, sharpe_ratio=sharpe, win_rate=win, max_drawdown=dd,
                           equity_curve=[0.0] * (WARMUP + 252 * years))


# Measured on SPY, 2021-06-14 to 2026-06-12.
SPY = {
    "momentum": report(-0.0170, -3.0423, 0.4000, -0.0424, 5),
    "mean_reversion": report(0.0163, -3.4360, 0.8333, -0.0104, 5),
    "ml": report(-0.0233, -3.2174, 0.3846, -0.0560, 5),
}


def test_sharpe_no_longer_drowns_out_the_other_metrics():
    best, scores = make_meta().select_best(SPY)
    assert best == "mean_reversion"
    assert scores["score"] == pytest.approx(0.7)  # best on all but Sharpe (0.3)


def test_smaller_drawdown_scores_higher():
    scored = make_meta().score_reports({"small": report(dd=-0.05), "big": report(dd=-0.30)})
    assert scored["small"]["score"] > scored["big"]["score"]


def test_flags_when_nothing_beats_the_risk_free_rate():
    _, scores = make_meta().select_best(SPY)
    assert scores["beats_risk_free"] is False


def test_prefers_a_strategy_that_beats_the_risk_free_rate():
    best, scores = make_meta().select_best({
        "flashy": report(ret=0.03, sharpe=3.0, win=0.9, dd=-0.01),
        "useful": report(ret=0.06, sharpe=0.5, win=0.5, dd=-0.10),
    })
    assert best == "useful"
    assert scores["beats_risk_free"] is True


def test_annual_return_ignores_warmup_bars():
    scored = make_meta().score_reports({"a": report(ret=0.045, years=1)})
    assert scored["a"]["annual_return"] == pytest.approx(0.045)


def test_tied_and_single_strategy_pools_work():
    scored = make_meta().score_reports({"a": report(), "b": report()})
    assert scored["a"]["score"] == scored["b"]["score"]
    assert make_meta().select_best({"only": report()})[0] == "only"
