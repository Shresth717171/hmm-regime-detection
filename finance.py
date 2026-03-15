"""
applications/finance.py
-----------------------
HMM-based market regime detection for financial time series.

Fits a K-state Gaussian HMM to daily returns + realised volatility,
labels each state (Bull / Bear / Crisis), and generates regime signals.
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from ..hmm.gaussian_hmm import GaussianHMM, select_n_states

logger = logging.getLogger(__name__)


class MarketRegimeDetector:
    """
    Detects market regimes using a Gaussian HMM fitted to:
      - Log returns
      - Rolling realised volatility
      - Optional: volume, spread, other features

    Parameters
    ----------
    n_states     : int   number of regimes (default 3: Bull / Bear / Crisis)
    vol_window   : int   rolling window for realised vol feature (days)
    n_init       : int   Baum-Welch random restarts
    random_state : int
    """

    REGIME_LABELS = {
        0: "Bull",
        1: "Bear",
        2: "Crisis",
        3: "Recovery",
    }

    def __init__(self,
                 n_states:     int = 3,
                 vol_window:   int = 20,
                 n_init:       int = 20,
                 random_state: Optional[int] = 42):
        self.n_states     = n_states
        self.vol_window   = vol_window
        self.n_init       = n_init
        self.random_state = random_state
        self.model        = None
        self._state_map   = {}   # maps model state → regime label

    def fit(self, prices: pd.Series) -> 'MarketRegimeDetector':
        """
        Fit regime model on a price series.

        Parameters
        ----------
        prices : pd.Series  adjusted close prices

        Returns
        -------
        self
        """
        X, index = self._build_features(prices)
        self._feature_index = index

        self.model = GaussianHMM(
            n_states     = self.n_states,
            covariance   = 'full',
            n_iter       = 200,
            tol          = 1e-5,
            n_init       = self.n_init,
            random_state = self.random_state,
        )
        self.model.fit(X)

        # Auto-label states by mean return (ascending: crisis → bull)
        states       = self.model.predict(X)
        mean_returns = np.array([X[states == i, 0].mean() for i in range(self.n_states)])
        sorted_idx   = np.argsort(mean_returns)   # lowest return = state 0 (crisis)

        labels = ["Crisis", "Bear", "Bull", "Recovery"]
        self._state_map = {int(sorted_idx[i]): labels[i]
                           for i in range(self.n_states)}

        logger.info(f"Fitted {self.n_states}-state regime model. LL={self.model.ll_:.4f}")
        for s, label in self._state_map.items():
            mask = states == s
            logger.info(
                f"  State {s} ({label}): "
                f"μ_ret={X[mask,0].mean()*100:.3f}%, "
                f"μ_vol={X[mask,1].mean()*100:.3f}%, "
                f"n={mask.sum()}"
            )
        return self

    def predict(self, prices: pd.Series) -> pd.DataFrame:
        """
        Predict regime labels and posterior probabilities.

        Returns
        -------
        pd.DataFrame  columns: regime (str), regime_id (int), prob_0..prob_K,
                      confidence (max posterior probability)
        """
        self._check_fitted()
        X, index = self._build_features(prices)

        state_ids = self.model.predict(X)
        proba     = self.model.predict_proba(X)

        results = pd.DataFrame(index=index)
        results['regime_id']  = state_ids
        results['regime']     = [self._state_map.get(s, f"State_{s}") for s in state_ids]
        results['confidence'] = proba.max(axis=1)

        for k in range(self.n_states):
            label = self._state_map.get(k, f"State_{k}")
            results[f'prob_{label}'] = proba[:, k]

        return results

    def regime_statistics(self, prices: pd.Series) -> pd.DataFrame:
        """
        Compute summary statistics per regime.
        """
        X, index = self._build_features(prices)
        states   = self.model.predict(X)
        returns  = X[:, 0]
        vols     = X[:, 1]

        rows = []
        for s in range(self.n_states):
            mask  = states == s
            label = self._state_map.get(s, f"State_{s}")
            rows.append({
                'Regime':           label,
                'Days':             int(mask.sum()),
                'Pct of Sample':    f"{mask.mean()*100:.1f}%",
                'Mean Daily Return':f"{returns[mask].mean()*100:.3f}%",
                'Ann. Return':      f"{returns[mask].mean()*252*100:.1f}%",
                'Daily Vol':        f"{vols[mask].mean()*100:.3f}%",
                'Ann. Vol':         f"{vols[mask].mean()*np.sqrt(252)*100:.1f}%",
                'Sharpe (ann.)':    f"{(returns[mask].mean()*252) / (vols[mask].mean()*np.sqrt(252)+1e-8):.2f}",
            })
        return pd.DataFrame(rows)

    def transition_matrix(self) -> pd.DataFrame:
        """Return the learned transition matrix as a labelled DataFrame."""
        self._check_fitted()
        labels = [self._state_map.get(i, f"S{i}") for i in range(self.n_states)]
        return pd.DataFrame(self.model.A_.round(4),
                            index=[f"From {l}" for l in labels],
                            columns=[f"To {l}" for l in labels])

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _build_features(self, prices: pd.Series) -> Tuple[np.ndarray, pd.DatetimeIndex]:
        rets = np.log(prices / prices.shift(1)).dropna()
        vol  = rets.rolling(self.vol_window).std().dropna()
        rets = rets[vol.index]
        X    = np.column_stack([rets.values, vol.values])
        return X, vol.index

    def _check_fitted(self):
        if self.model is None or not self.model.is_fitted:
            raise RuntimeError("Call fit() before predict().")


if __name__ == "__main__":
    import yfinance as yf
    logging.basicConfig(level=logging.INFO)

    prices = yf.download("^GSPC", start="2005-01-01", end="2023-12-31",
                          auto_adjust=True, progress=False)["Close"].squeeze()

    detector = MarketRegimeDetector(n_states=3, random_state=42)
    detector.fit(prices)

    results = detector.predict(prices)
    print("\nRegime Statistics:")
    print(detector.regime_statistics(prices).to_string(index=False))

    print("\nTransition Matrix:")
    print(detector.transition_matrix().to_string())

    print(f"\nCurrent regime: {results['regime'].iloc[-1]} "
          f"(confidence: {results['confidence'].iloc[-1]:.3f})")
