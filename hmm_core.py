"""
hmm_core.py
-----------
Pure NumPy implementation of the three fundamental HMM algorithms:
  1. Forward Algorithm      — compute P(O | λ)
  2. Viterbi Algorithm      — decode optimal state sequence
  3. Baum-Welch EM          — learn parameters λ* from observations

All computations are performed in log-space to prevent floating-point
underflow for long sequences (T > 300).

References
----------
Rabiner (1989). A Tutorial on Hidden Markov Models.
Proceedings of the IEEE, 77(2), 257–286.
"""

import logging
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

LOG_ZERO = -np.inf   # log(0)
EPS      = 1e-300    # floor for numerical stability


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def log_sum_exp(log_probs: np.ndarray, axis: int = 0) -> np.ndarray:
    """
    Numerically stable log-sum-exp along an axis.
    log Σ exp(x_i) = x* + log Σ exp(x_i - x*)  where x* = max(x)
    """
    x_max = np.max(log_probs, axis=axis, keepdims=True)
    stable = log_probs - x_max
    result = np.log(np.sum(np.exp(stable), axis=axis) + EPS) + x_max.squeeze(axis=axis)
    return result


def safe_log(x: np.ndarray) -> np.ndarray:
    """Element-wise log with floor to avoid log(0)."""
    return np.log(np.maximum(x, EPS))


# ─────────────────────────────────────────────────────────────────────────────
# Forward Algorithm
# ─────────────────────────────────────────────────────────────────────────────

def forward(log_pi: np.ndarray,
            log_A: np.ndarray,
            log_B: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Forward algorithm in log-space.

    Parameters
    ----------
    log_pi : (K,)     log initial state probabilities
    log_A  : (K, K)   log transition matrix
    log_B  : (T, K)   log emission probabilities for each observation

    Returns
    -------
    log_alpha : (T, K)   forward variables
    log_likelihood : float
    """
    T, K = log_B.shape
    log_alpha = np.full((T, K), LOG_ZERO)

    # Initialisation
    log_alpha[0] = log_pi + log_B[0]

    # Recursion
    for t in range(1, T):
        for j in range(K):
            # log Σ_i alpha_{t-1}(i) * A_{ij}
            log_alpha[t, j] = log_sum_exp(log_alpha[t-1] + log_A[:, j]) + log_B[t, j]

    log_likelihood = log_sum_exp(log_alpha[-1])
    return log_alpha, float(log_likelihood)


def forward_vectorised(log_pi: np.ndarray,
                        log_A: np.ndarray,
                        log_B: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Vectorised forward algorithm — same as forward() but faster via broadcasting.
    Preferred for production use.
    """
    T, K = log_B.shape
    log_alpha = np.full((T, K), LOG_ZERO)
    log_alpha[0] = log_pi + log_B[0]

    for t in range(1, T):
        # (K,) = logsumexp over K states of (K,) + (K, K) broadcast
        log_alpha[t] = log_sum_exp(
            log_alpha[t-1][:, None] + log_A, axis=0
        ) + log_B[t]

    log_likelihood = log_sum_exp(log_alpha[-1])
    return log_alpha, float(log_likelihood)


# ─────────────────────────────────────────────────────────────────────────────
# Backward Algorithm
# ─────────────────────────────────────────────────────────────────────────────

def backward(log_A: np.ndarray,
             log_B: np.ndarray) -> np.ndarray:
    """
    Backward algorithm in log-space.

    Parameters
    ----------
    log_A : (K, K)   log transition matrix
    log_B : (T, K)   log emission probabilities

    Returns
    -------
    log_beta : (T, K)   backward variables
    """
    T, K = log_B.shape
    log_beta = np.full((T, K), LOG_ZERO)
    log_beta[-1] = 0.0  # log(1) = 0

    for t in range(T-2, -1, -1):
        log_beta[t] = log_sum_exp(
            log_A + log_B[t+1] + log_beta[t+1], axis=1
        )

    return log_beta


# ─────────────────────────────────────────────────────────────────────────────
# Viterbi Algorithm
# ─────────────────────────────────────────────────────────────────────────────

def viterbi(log_pi: np.ndarray,
            log_A: np.ndarray,
            log_B: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Viterbi algorithm — finds the most likely state sequence.

    Parameters
    ----------
    log_pi : (K,)     log initial state probabilities
    log_A  : (K, K)   log transition matrix
    log_B  : (T, K)   log emission probabilities

    Returns
    -------
    states     : (T,)   most likely state sequence (integer labels)
    log_prob   : float  log-probability of the optimal path
    """
    T, K = log_B.shape
    log_delta = np.full((T, K), LOG_ZERO)
    psi       = np.zeros((T, K), dtype=int)

    # Initialisation
    log_delta[0] = log_pi + log_B[0]

    # Recursion
    for t in range(1, T):
        trans = log_delta[t-1][:, None] + log_A   # (K, K)
        psi[t]       = np.argmax(trans, axis=0)
        log_delta[t] = np.max(trans, axis=0) + log_B[t]

    # Backtrack
    states = np.zeros(T, dtype=int)
    states[-1] = int(np.argmax(log_delta[-1]))

    for t in range(T-2, -1, -1):
        states[t] = psi[t+1, states[t+1]]

    return states, float(np.max(log_delta[-1]))


# ─────────────────────────────────────────────────────────────────────────────
# Baum-Welch EM
# ─────────────────────────────────────────────────────────────────────────────

def compute_posteriors(log_alpha: np.ndarray,
                        log_beta:  np.ndarray,
                        log_A:     np.ndarray,
                        log_B:     np.ndarray,
                        log_likelihood: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute posterior state probabilities γ and ξ.

    Returns
    -------
    log_gamma : (T, K)      log P(s_t = i | O, λ)
    log_xi    : (T-1, K, K) log P(s_t = i, s_{t+1} = j | O, λ)
    """
    T, K = log_alpha.shape

    # γ_t(i) = α_t(i) * β_t(i) / P(O|λ)
    log_gamma = log_alpha + log_beta - log_likelihood  # (T, K)

    # ξ_t(i,j) = α_t(i) * A_ij * B_j(o_{t+1}) * β_{t+1}(j) / P(O|λ)
    log_xi = np.full((T-1, K, K), LOG_ZERO)
    for t in range(T-1):
        log_xi[t] = (log_alpha[t][:, None]
                     + log_A
                     + log_B[t+1][None, :]
                     + log_beta[t+1][None, :]
                     - log_likelihood)

    return log_gamma, log_xi


def baum_welch_discrete(observations: np.ndarray,
                         K: int,
                         n_symbols: int,
                         n_iter: int = 100,
                         tol: float = 1e-4,
                         n_init: int = 5,
                         random_state: Optional[int] = None) -> dict:
    """
    Baum-Welch EM for Discrete HMM.

    Parameters
    ----------
    observations : (T,)   integer-valued observations in {0, ..., n_symbols-1}
    K            : int    number of hidden states
    n_symbols    : int    size of observation alphabet
    n_iter       : int    max EM iterations
    tol          : float  convergence threshold on log-likelihood improvement
    n_init       : int    number of random restarts (best is kept)
    random_state : int    random seed

    Returns
    -------
    dict with keys: pi, A, B (emission matrix), log_likelihood, n_iter_run
    """
    rng = np.random.default_rng(random_state)
    T   = len(observations)
    best_ll   = -np.inf
    best_params = None

    for init in range(n_init):
        # Random initialisation
        pi = rng.dirichlet(np.ones(K))
        A  = rng.dirichlet(np.ones(K), size=K)
        B  = rng.dirichlet(np.ones(n_symbols), size=K)  # (K, n_symbols)

        log_likelihood_prev = -np.inf
        n_iter_run = 0

        for iteration in range(n_iter):
            # --- E-step ---
            log_B_obs = safe_log(B[:, observations]).T   # (T, K)
            log_alpha, ll = forward_vectorised(safe_log(pi), safe_log(A), log_B_obs)
            log_beta       = backward(safe_log(A), log_B_obs)
            log_gamma, log_xi = compute_posteriors(log_alpha, log_beta, safe_log(A), log_B_obs, ll)

            gamma = np.exp(log_gamma)   # (T, K)
            xi    = np.exp(log_xi)      # (T-1, K, K)

            # --- M-step ---
            pi_new = gamma[0] / (gamma[0].sum() + EPS)

            A_num = xi.sum(axis=0)   # (K, K)
            A_new = A_num / (A_num.sum(axis=1, keepdims=True) + EPS)

            B_new = np.zeros((K, n_symbols))
            for v in range(n_symbols):
                mask = (observations == v)
                B_new[:, v] = gamma[mask].sum(axis=0)
            B_new = B_new / (B_new.sum(axis=1, keepdims=True) + EPS)

            pi, A, B = pi_new, A_new, B_new
            n_iter_run = iteration + 1

            # Check convergence
            if abs(ll - log_likelihood_prev) < tol:
                logger.debug(f"Init {init}: converged at iteration {iteration}, LL={ll:.4f}")
                break
            log_likelihood_prev = ll

        if ll > best_ll:
            best_ll = ll
            best_params = {'pi': pi.copy(), 'A': A.copy(), 'B': B.copy(),
                           'log_likelihood': ll, 'n_iter_run': n_iter_run}

    return best_params


# ─────────────────────────────────────────────────────────────────────────────
# Quick demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(42)

    # Synthetic 2-state HMM
    K, T, V = 2, 500, 4
    pi_true = np.array([0.6, 0.4])
    A_true  = np.array([[0.95, 0.05], [0.10, 0.90]])
    B_true  = np.array([[0.7, 0.2, 0.07, 0.03],
                         [0.1, 0.1, 0.4,  0.4]])

    # Generate observations
    states = np.zeros(T, dtype=int)
    obs    = np.zeros(T, dtype=int)
    states[0] = rng.choice(K, p=pi_true)
    obs[0]    = rng.choice(V, p=B_true[states[0]])
    for t in range(1, T):
        states[t] = rng.choice(K, p=A_true[states[t-1]])
        obs[t]    = rng.choice(V, p=B_true[states[t]])

    # Learn parameters
    params = baum_welch_discrete(obs, K=2, n_symbols=V, n_iter=100, n_init=5, random_state=0)
    print(f"\nLog-likelihood: {params['log_likelihood']:.4f}")
    print(f"Learned A:\n{params['A'].round(3)}")
    print(f"True A:\n{A_true}")

    # Decode
    log_B_obs = safe_log(params['B'][:, obs]).T
    decoded, _ = viterbi(safe_log(params['pi']), safe_log(params['A']), log_B_obs)
    accuracy = np.mean(decoded == states)
    # Account for label switching
    accuracy = max(accuracy, 1 - accuracy)
    print(f"\nViterbi state accuracy: {accuracy:.3f}")
