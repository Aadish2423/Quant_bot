from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from backtester.agent_interface import Signal, SignalType, StrategyAgent


class MeanReversionAgent(StrategyAgent):
    """
    Mean-reversion strategy.

    Logic:
    - Long when price is significantly below moving average (z-score < -threshold)
    - Short when price is significantly above moving average (z-score > threshold)
    - Exit when price reverts toward mean (z-score between -exit_threshold and exit_threshold)
    - Only trades in regimes likely to support mean reversion:
      SIDEWAYS, HIGH_VOLATILITY, UNCERTAIN.
    """

    def __init__(
        self,
        lookback: int = 20,
        zscore_threshold: float = 2.0,
        exit_threshold: float = 0.5,
        allowed_regimes: set[str] | None = None,
    ) -> None:
        self.lookback = lookback
        self.zscore_threshold = zscore_threshold
        self.exit_threshold = exit_threshold
        self.allowed_regimes = allowed_regimes or {
            "SIDEWAYS",
            "HIGH VOLATILITY",
            "UNCERTAIN",
        }
        self._last_signal: Signal | None = None

    def get_agent_name(self) -> str:
        return (
            f"MeanReversionAgent_L{self.lookback}_Z{self.zscore_threshold:.1f}"
            f"_Exit{self.exit_threshold:.1f}"
        )

    def generate_signal(
        self,
        ticker: str,
        data: pd.DataFrame,
        regime: str,
        portfolio_snapshot: dict,
    ) -> Signal:
        if len(data) < self.lookback + 1:
            return Signal(
                SignalType.HOLD,
                ticker,
                strength=0.0,
                metadata={"reason": "insufficient_history", "regime": regime},
            )

        closes = data["Close"].astype(float)
        rolling_mean = closes.rolling(self.lookback).mean()
        rolling_std = closes.rolling(self.lookback).std()
        zscore = (closes.iloc[-1] - rolling_mean.iloc[-1]) / rolling_std.iloc[-1]

        if regime not in self.allowed_regimes:
            if portfolio_snapshot["positions"].get(ticker):
                return Signal(
                    SignalType.SELL,
                    ticker,
                    strength=0.8,
                    metadata={
                        "reason": "regime_not_allowed",
                        "regime": regime,
                        "zscore": float(zscore),
                    },
                )
            return Signal(
                SignalType.HOLD,
                ticker,
                strength=0.0,
                metadata={"reason": "regime_not_allowed", "regime": regime},
            )

        # Entry conditions
        if zscore < -self.zscore_threshold:
            # Strongly below mean - go long
            self._last_signal = Signal(
                SignalType.BUY,
                ticker,
                strength=self._normalise_strength(abs(zscore), self.zscore_threshold),
                target_weight=0.95,
                metadata={
                    "reason": "strong_oversold",
                    "regime": regime,
                    "zscore": float(zscore),
                },
            )
            return self._last_signal

        if zscore > self.zscore_threshold:
            # Strongly above mean - go short (if supported)
            self._last_signal = Signal(
                SignalType.SELL,
                ticker,
                strength=self._normalise_strength(zscore, self.zscore_threshold),
                target_weight=0.95,
                metadata={
                    "reason": "strong_overbought",
                    "regime": regime,
                    "zscore": float(zscore),
                },
            )
            return self._last_signal

        # Exit conditions
        if portfolio_snapshot["positions"].get(ticker):
            if abs(zscore) < self.exit_threshold:
                self._last_signal = Signal(
                    SignalType.SELL,
                    ticker,
                    strength=0.6,
                    metadata={
                        "reason": "mean_reversion_exit",
                        "regime": regime,
                        "zscore": float(zscore),
                    },
                )
                return self._last_signal

        return Signal(
            SignalType.HOLD,
            ticker,
            strength=0.0,
            metadata={
                "reason": "no_signal",
                "regime": regime,
                "zscore": float(zscore),
            },
        )

    @staticmethod
    def _normalise_strength(value: float, threshold: float) -> float:
        if value <= threshold:
            return 0.0
        return min(1.0, 0.5 + (value - threshold) / max(threshold, 0.001))