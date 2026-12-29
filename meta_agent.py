"""
meta_agent.py
─────────────
Meta-agent that selects the best performing trading strategy
based on regime-aware performance metrics and explainability scores.

Usage:
    python meta_agent.py [--config CONFIG_PATH]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

# Project root imports
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtester.engine import BacktestEngine, BacktestConfig
from backtester.analytics import PerformanceReport, PerformanceAnalytics
from strategies.momentum import MomentumAgent
from strategies.mean_reversion_agent import MeanReversionAgent

# ── logging setup ─────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger(__name__)

# ── strategy registry ───────────────────────────────────────────


def strategy_factory(name: str, config: dict[str, Any]) -> Any:
    """
    Factory that creates a strategy agent from config.

    Args:
        name: Strategy identifier (must match keys below).
        config: Full config dict, from which strategy-specific params are extracted.

    Returns:
        Instantiated StrategyAgent subclass.
    """
    factories = {
        "momentum": lambda c: MomentumAgent(
            lookback=c["momentum"]["lookback"],
            threshold=c["momentum"]["threshold"],
        ),
        "mean_reversion": lambda c: MeanReversionAgent(
            lookback=c["mean_reversion"]["lookback"],
            zscore_threshold=c["mean_reversion"]["zscore_threshold"],
        ),
    }
    if name not in factories:
        raise ValueError(f"Unknown strategy: {name}. Available: {list(factories.keys())}")
    return factories[name](config)


def load_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_market_data(ticker: str = "SPY") -> pd.DataFrame:
    """
    Load the OHLCV DataFrame for a ticker.

    Reads the pre-generated CSV produced by data_pipeline.run()
    (data/<ticker>_full.csv).  If it is missing, regenerates it.
    """
    csv_path = Path("data") / f"{ticker}_full.csv"
    if not csv_path.is_file():
        log.info(f"{csv_path} not found — regenerating via data_pipeline.run()")
        from data_pipeline import run as build_dataset
        build_dataset(ticker)
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    return df


def build_regime_series(df: pd.DataFrame) -> pd.Series:
    """
    Build a per-bar regime label series aligned to df.index.

    Uses the same trend logic as regeim_detection.strategy_moving_average,
    vectorised over the whole history so every bar gets a label.  The labels
    (BULLISH / BEARISH / SIDEWAYS / UNCERTAIN) are exactly the canonical set
    the strategy agents filter on via their `allowed_regimes`.

    Bars without enough history for MA200 are labelled UNKNOWN (they fall in
    the engine's warmup window and are skipped anyway).
    """
    close = df["Close"].astype(float)
    ma50 = close.rolling(50).mean()
    ma200 = close.rolling(200).mean()
    trend = (close - ma200) / ma200

    import numpy as np

    regime = np.select(
        [
            (close > ma200) & (ma50 > ma200),
            (close < ma200) & (ma50 < ma200),
            trend.abs() < 0.03,
        ],
        ["BULLISH", "BEARISH", "SIDEWAYS"],
        default="UNCERTAIN",
    )
    series = pd.Series(regime, index=df.index, name="regime")
    # Anything without a valid MA200 (NaN trend) is unclassifiable.
    series[ma200.isna()] = "UNKNOWN"
    return series


# ── meta-agent logic ────────────────────────────────────────────

class MetaAgent:
    """
    Runs multiple strategy agents in parallel and selects the best one
    based on weighted performance metrics and explainability scores.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.warmup_bars = 200
        self.engine = BacktestEngine(
            BacktestConfig(
                initial_capital=config["paper_capital"],
                warmup_bars=self.warmup_bars,
            )
        )
        self.strategies = self._build_strategy_pool()

    def _build_strategy_pool(self) -> dict[str, Any]:
        """Instantiate all strategies from config."""
        return {
            name: strategy_factory(name, self.config)
            for name in self.config.get("strategy_pool", ["momentum"])
        }

    def run_all(self, data: dict[str, pd.DataFrame], regime_map: dict[str, pd.Series]) -> dict[str, PerformanceReport]:
        """Run every strategy and return reports keyed by strategy name."""
        reports = {}
        for name, agent in self.strategies.items():
            log.info(f"Running backtest for strategy: {name}")
            report = self.engine.run(agent=agent, data=data, regime_map=regime_map)
            reports[name] = report
        return reports

    def score_reports(self, reports: dict[str, PerformanceReport]) -> dict[str, dict[str, Any]]:
        """
        Score every strategy relative to the others in the pool.

        Each metric is rescaled to 0-1 across the pool (1 = best, 0 = worst)
        before the config.yaml 'scoring_weights' are applied, so a weight means
        what it says whatever the metric's natural size.  max_drawdown is
        stored as a negative number, so for all four metrics higher is better.

        Scores only rank strategies within one pool: 1.0 means "best here",
        not "good".  'beats_risk_free' is the absolute check.
        """
        w = self.config.get("scoring_weights", {})
        weights = {
            "total_return": w.get("return", 0.4),
            "sharpe": w.get("sharpe", 0.3),
            "win_rate": w.get("win_rate", 0.2),
            "max_drawdown": w.get("drawdown", 0.1),
        }
        metrics = {
            name: {
                "total_return": r.total_return,
                "sharpe": r.sharpe_ratio,
                "win_rate": r.win_rate,
                "max_drawdown": r.max_drawdown,
            }
            for name, r in reports.items()
        }

        scores = {name: 0.0 for name in reports}
        for metric, weight in weights.items():
            values = [m[metric] for m in metrics.values()]
            low, span = min(values), max(values) - min(values)
            for name, m in metrics.items():
                # All strategies tied on this metric: same neutral value for each.
                scaled = (m[metric] - low) / span if span > 0 else 0.5
                scores[name] += weight * scaled

        risk_free = self.config.get("backtesting", {}).get("risk_free_rate", 0.04)
        result = {}
        for name, r in reports.items():
            annual_return = self._annual_return(r)
            result[name] = {
                "score": scores[name],
                **metrics[name],
                "annual_return": annual_return,
                "beats_risk_free": annual_return > risk_free,
            }
        return result

    def _annual_return(self, report: PerformanceReport) -> float:
        """Yearly return over the bars actually traded (warmup excluded)."""
        trading_days = self.config.get("backtesting", {}).get("trading_days", 252)
        bars = len(report.equity_curve) - self.warmup_bars
        if bars <= 0:
            return 0.0
        return (1 + report.total_return) ** (trading_days / bars) - 1

    def select_best(self, reports: dict[str, PerformanceReport]) -> tuple[str, dict[str, Any]]:
        """
        Return the best strategy's name + scores.

        Strategies that beat the risk-free rate are preferred.  If none does,
        the top-ranked one is still returned for reporting, with
        'beats_risk_free' False so callers can say it isn't worth trading.
        """
        scored = self.score_reports(reports)
        candidates = [n for n in scored if scored[n]["beats_risk_free"]] or list(scored)
        best_name = max(candidates, key=lambda n: scored[n]["score"])
        return best_name, scored[best_name]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-strategy backtest and select best agent.")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    # Load market data and regime map
    spy = load_market_data("SPY")
    data = {"SPY": spy}

    # Build regime labels.  Prefer a cached data/regimes.csv if present;
    # otherwise derive them from price history and cache for next time.
    regime_path = Path("data/regimes.csv")
    if regime_path.is_file():
        regime_series = pd.read_csv(regime_path, index_col=0, parse_dates=True)["regime"]
        regime_series = regime_series.reindex(spy.index, method="ffill").fillna("UNKNOWN")
    else:
        regime_series = build_regime_series(spy)
        regime_series.to_csv(regime_path, header=True)
        log.info(f"Wrote regime labels → {regime_path}")

    counts = regime_series.value_counts().to_dict()
    log.info(f"Regime distribution: {counts}")
    regime_map = {"SPY": regime_series}

    meta = MetaAgent(config)
    reports = meta.run_all(data=data, regime_map=regime_map)
    best_name, best_scores = meta.select_best(reports)

    if best_scores["beats_risk_free"]:
        log.info(f"\n🏆 Selected Agent: {best_name}")
    else:
        log.info(f"\n⚠️ No strategy beat the risk-free rate. Best of the pool: {best_name}")
    log.info(f"📊 Scores: {best_scores}")

    # Print full report for best strategy
    PerformanceAnalytics.print_report(reports[best_name])


if __name__ == "__main__":
    main()