# strategies/mean_reversion.py
from config import load_config
import pandas as pd

class MeanReversionStrategy:
    """
    Simple mean-reversion strategy:
    - If price is > moving average + zscore_threshold -> short
    - If price is < moving average - zscore_threshold -> long
    """
    def __init__(self, lookback: int = 20, zscore_threshold: float = 2.0):
        self.lookback = lookback
        self.zscore_threshold = zscore_threshold

    def generate_signals(self, prices: pd.Series) -> pd.Series[bool]:
        """
        Returns a boolean Series where True = short, False = long.
        """
        signals = pd.Series(False, index=prices.index)
        window = prices.rolling(self.lookback).mean()
        std = prices.rolling(self.lookback).std()
        zscore = (prices - window) / std

        # Long when price is below mean - zscore_threshold * std
        long_condition = prices < (window - self.zscore_threshold * std)
        # Short when price is above mean + zscore_threshold * std
        short_condition = prices > (window + self.zscore_threshold * std)

        signals[long_condition] = True        # True = long signal
        signals[short_condition] = False      # False = no signal (short when True)
        return signals