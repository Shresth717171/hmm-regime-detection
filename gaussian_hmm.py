"""
gaussian_hmm.py
---------------
Gaussian HMM — continuous observations with multivariate Gaussian emissions.
Supports full, diagonal, and tied covariance structures.

Each state i emits: o_t ~ N(mu_i, Sigma_i)
"""

import logging
from typing import Literal, Optional, Tuple

import numpy as np
from scipy.stats import multivariate_normal

from .hmm_core import (forward_vectorised, backward, viterbi,
                        compute_posteriors, safe_log, log_sum_exp, EPS)

logger = logging.getLogger(__name__)


class GaussianHMM:
    """
    Hidden Markov Model with multivariate Gaussian emissions.

    Parameters
    ----------
    n_states     : int     number of hidden states K
    covariance   : str     'full' | 'diagonal' | 'tied'
    n_iter       : int     max Baum-Welch iterations
    tol          : float   convergence threshold
    n_init       : int     random restarts (keep best)
    random_state : int     seed
    """

    def __init__(self,
                 n_states:     int = 3,
                 covariance:   Literal['full', 'diagonal', 'tied'] = 'full',
                 n_iter:       int = 100,
                 tol:          float = 1e-4,
                 n_init:       int  = 10,
                 random_state: Optional[int] = None):
        self.K            = n_states
        self.covariance   = covariance
        self.n_iter       = n_iter
        self.tol          = tol
        self.n_init       = n_init
        self.random_state = random_state
        self.is_fitted    = False

    def fit(self, X: np.ndarray) -> 'GaussianHMM':
        """
        Fit the model via Baum-Welch EM.

        Parameters
        ----------
        X : (T, D)  observation sequence

        Returns
        -------
        self
        """
        X = np.atleast_2d(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        T, D = X.shape
        rng  = np.random.default_rng(self.random_state)

        best_ll     = -np.inf
        best_params = None

        for init in range(self.n_init):
            pi, A, means, covars = self._initialise(X, rng)
            ll_prev = -np.inf

            for iteration in range(self.n_iter):
                # E-step: compute log emission probs
                log_B = self._log_emission(X, means, covars)   # (T, K)

                log_alpha, ll = forward_vectorised(safe_log(pi), safe_log(A), log_B)
                log_beta       = backward(safe_log(A), log_B)
                log_gamma, log_xi = compute_posteriors(
                    log_alpha, log_beta, safe_log(A), log_B, ll)

                gamma = np.exp(log_gamma)   # (T, K)
                xi    = np.exp(log_xi)      # (T-1, K, K)

                # M-step
                pi     = gamma[0] / (gamma[0].sum() + EPS)
                A_num  = xi.sum(axis=0)
                A      = A_num / (A_num.sum(axis=1, keepdims=True) + EPS)
                means, covars = self._update_emissions(X, gamma)

                if abs(ll - ll_prev) < self.tol:
                    logger.debug(f"Init {init}: converged iter {iteration}, LL={ll:.4f}")
                    break
                ll_prev = ll

            if ll > best_ll:
                best_ll     = ll
                best_params = dict(pi=pi.copy(), A=A.copy(),
                                   means=means.copy(), covars=[c.copy() for c in covars],
                                   log_likelihood=ll)

        self.pi_     = best_params['pi']
        self.A_      = best_params['A']
        self.means_  = best_params['means']
        self.covars_ = best_params['covars']
        self.ll_     = best_params['log_likelihood']
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return most likely state sequence via Viterbi."""
        self._check_fitted()
        X = np.atleast_2d(X)
        log_B = self._log_emission(X, self.means_, self.covars_)
        states, _ = viterbi(safe_log(self.pi_), safe_log(self.A_), log_B)
        return states

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return posterior state probabilities P(s_t | O, λ)."""
        self._check_fitted()
        X = np.atleast_2d(X)
        log_B  = self._log_emission(X, self.means_, self.covars_)
        log_alpha, ll = forward_vectorised(safe_log(self.pi_), safe_log(self.A_), log_B)
        log_beta       = backward(safe_log(self.A_), log_B)
        log_gamma, _   = compute_posteriors(log_alpha, log_beta,
                                             safe_log(self.A_), log_B, ll)
        return np.exp(log_gamma)   # (T, K)

    def score(self, X: np.ndarray) -> float:
        """Return log-likelihood per observation."""
        self._check_fitted()
        X = np.atleast_2d(X)
        log_B  = self._log_emission(X, self.means_, self.covars_)
        _, ll  = forward_vectorised(safe_log(self.pi_), safe_log(self.A_), log_B)
        return ll / len(X)

    def aic(self, X: np.ndarray) -> float:
        """Akaike Information Criterion."""
        n_params = self._count_params(X.shape[1] if X.ndim > 1 else 1)
        return -2 * self.score(X) * len(X) + 2 * n_params

    def bic(self, X: np.ndarray) -> float:
        """Bayesian Information Criterion."""
        T = len(X)
        n_params = self._count_params(X.shape[1] if X.ndim > 1 else 1)
        return -2 * self.score(X) * T + n_params * np.log(T)

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _initialise(self, X, rng):
        T, D = X.shape
        K    = self.K

        # K-means-like init: pick K random data points as initial means
        idx   = rng.choice(T, K, replace=False)
        means = X[idx].copy()   # (K, D)

        # Small identity covariances
        covars = [np.eye(D) * X.var(axis=0).mean() for _ in range(K)]

        # Uniform init + small noise
        pi = np.ones(K) / K
        A  = rng.dirichlet(np.ones(K) * 5, size=K)

        return pi, A, means, covars

    def _log_emission(self, X, means, covars) -> np.ndarray:
        """Compute log P(o_t | state i) for all t, i. Returns (T, K)."""
        T, D = X.shape
        log_B = np.zeros((T, self.K))
        for i in range(self.K):
            try:
                log_B[:, i] = multivariate_normal.logpdf(X, mean=means[i], cov=covars[i])
            except Exception:
                log_B[:, i] = -1e10
        return log_B

    def _update_emissions(self, X, gamma):
        T, D = X.shape
        K    = self.K
        means  = np.zeros((K, D))
        covars = []

        gamma_sum = gamma.sum(axis=0) + EPS   # (K,)

        for i in range(K):
            w = gamma[:, i] / gamma_sum[i]
            means[i] = (w[:, None] * X).sum(axis=0)

            diff  = X - means[i]
            cov_i = (w[:, None] * diff).T @ diff

            if self.covariance == 'diagonal':
                cov_i = np.diag(np.diag(cov_i))
            elif self.covariance == 'tied':
                pass   # will average below

            # Regularise
            cov_i += 1e-6 * np.eye(D)
            covars.append(cov_i)

        if self.covariance == 'tied':
            avg_cov = np.mean(covars, axis=0)
            covars  = [avg_cov.copy() for _ in range(K)]

        return means, covars

    def _count_params(self, D):
        K = self.K
        n_pi   = K - 1
        n_A    = K * (K - 1)
        n_mean = K * D
        if self.covariance == 'full':
            n_cov = K * D * (D + 1) // 2
        elif self.covariance == 'diagonal':
            n_cov = K * D
        else:  # tied
            n_cov = D * (D + 1) // 2
        return n_pi + n_A + n_mean + n_cov

    def _check_fitted(self):
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")


# ─────────────────────────────────────────────────────────────────────────────
# Model selection helper
# ─────────────────────────────────────────────────────────────────────────────

def select_n_states(X: np.ndarray,
                    k_range: range = range(2, 9),
                    criterion: str = 'bic',
                    **hmm_kwargs) -> Tuple[int, dict]:
    """
    Select optimal K using AIC or BIC.

    Returns
    -------
    best_k  : int
    scores  : dict  {k: score}
    """
    scores = {}
    for k in k_range:
        model = GaussianHMM(n_states=k, **hmm_kwargs)
        model.fit(X)
        scores[k] = model.bic(X) if criterion == 'bic' else model.aic(X)
        logger.info(f"K={k}: {criterion.upper()}={scores[k]:.2f}")

    best_k = min(scores, key=scores.get)
    return best_k, scores


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import yfinance as yf

    # Fit 3-state HMM to S&P 500 returns + vol
    sp500 = yf.download("^GSPC", start="2010-01-01", end="2023-12-31",
                          auto_adjust=True, progress=False)["Close"]
    rets  = np.log(sp500 / sp500.shift(1)).dropna()
    vol   = rets.rolling(20).std().dropna()
    rets  = rets[vol.index]

    X = np.column_stack([rets.values, vol.values])

    model = GaussianHMM(n_states=3, n_init=10, random_state=42)
    model.fit(X)

    states = model.predict(X)
    print(f"\nLog-likelihood/obs: {model.score(X):.4f}")
    for i in range(3):
        mask = states == i
        print(f"\nState {i} ({mask.sum()} days):")
        print(f"  Mean return: {rets.values[mask].mean()*100:.3f}%")
        print(f"  Mean vol:    {vol.values[mask].mean()*100:.3f}%")

    best_k, scores = select_n_states(X, k_range=range(2, 6), n_init=5)
    print(f"\nBIC-selected K: {best_k}")
