from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from backtester.agent_interface import Signal, SignalType, StrategyAgent


class MomentumAgent(StrategyAgent):
    """
    Momentum strategy.

    Logic:
    - Long when short-term return is above the configured threshold.
    - Exit when momentum flips negative.
    - Only trades in regimes that are likely to support momentum:
      BULLISH, SIDEWAYS, UNCERTAIN.
    """

    def __init__(
        self,
        lookback: int = 20,
        threshold: float = 0.02,
        exit_lookback: int = 5,
        allowed_regimes: set[str] | None = None,
    ) -> None:
        self.lookback = lookback
        self.threshold = threshold
        self.exit_lookback = exit_lookback
        self.allowed_regimes = allowed_regimes or {
            "BULLISH",
            "SIDEWAYS",
            "UNCERTAIN",
        }
        self._last_signal: Signal | None = None

    def get_agent_name(self) -> str:
        return (
            f"MomentumAgent_L{self.lookback}_T{self.threshold:.3f}"
            f"_Exit{self.exit_lookback}"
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
        momentum = closes.iloc[-1] / closes.iloc[-(self.lookback + 1)] - 1.0

        if regime not in self.allowed_regimes:
            if portfolio_snapshot["positions"].get(ticker):
                return Signal(
                    SignalType.SELL,
                    ticker,
                    strength=0.8,
                    metadata={
                        "reason": "regime_not_allowed",
                        "regime": regime,
                        "momentum": float(momentum),
                    },
                )
            return Signal(
                SignalType.HOLD,
                ticker,
                strength=0.0,
                metadata={"reason": "regime_not_allowed", "regime": regime},
            )

        if momentum >= self.threshold:
            self._last_signal = Signal(
                SignalType.BUY,
                ticker,
                strength=self._normalise_strength(momentum, self.threshold),
                target_weight=0.95,
                metadata={
                    "reason": "positive_momentum",
                    "regime": regime,
                    "momentum": float(momentum),
                },
            )
            return self._last_signal

        if portfolio_snapshot["positions"].get(ticker):
            exit_momentum = closes.iloc[-1] / closes.iloc[-(self.exit_lookback + 1)] - 1.0
            if exit_momentum < 0:
                self._last_signal = Signal(
                    SignalType.SELL,
                    ticker,
                    strength=0.6,
                    metadata={
                        "reason": "short_term_momentum_reversal",
                        "regime": regime,
                        "momentum": float(momentum),
                        "exit_momentum": float(exit_momentum),
                    },
                )
                return self._last_signal

        return Signal(
            SignalType.HOLD,
            ticker,
            strength=0.0,
            metadata={"reason": "momentum_below_threshold", "regime": regime, "momentum": float(momentum)},
        )

    @staticmethod
    def _normalise_strength(momentum: float, threshold: float) -> float:
        if momentum <= threshold:
            return 0.0
        return min(1.0, 0.5 + (momentum - threshold) / max(threshold, 0.001))
