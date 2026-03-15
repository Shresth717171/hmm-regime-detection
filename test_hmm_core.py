"""
tests/test_hmm_core.py
----------------------
Unit tests for forward/backward, Viterbi, and Baum-Welch correctness.
Run with: pytest tests/ -v
"""

import numpy as np
import pytest
from hmm.hmm_core import (
    forward_vectorised, backward, viterbi,
    compute_posteriors, baum_welch_discrete,
    safe_log, log_sum_exp, EPS
)


def simple_hmm():
    """A known 2-state, 3-symbol HMM for testing."""
    pi = np.array([0.6, 0.4])
    A  = np.array([[0.7, 0.3],
                   [0.4, 0.6]])
    B  = np.array([[0.5, 0.4, 0.1],
                   [0.1, 0.3, 0.6]])
    return pi, A, B


def generate_sequence(pi, A, B, T=200, seed=42):
    rng = np.random.default_rng(seed)
    K, V = B.shape
    states = np.zeros(T, dtype=int)
    obs    = np.zeros(T, dtype=int)
    states[0] = rng.choice(K, p=pi)
    obs[0]    = rng.choice(V, p=B[states[0]])
    for t in range(1, T):
        states[t] = rng.choice(K, p=A[states[t-1]])
        obs[t]    = rng.choice(V, p=B[states[t]])
    return states, obs


class TestLogSumExp:
    def test_single_value(self):
        x = np.array([2.0])
        assert np.isclose(log_sum_exp(x), 2.0)

    def test_two_values(self):
        x = np.array([0.0, 0.0])
        assert np.isclose(log_sum_exp(x), np.log(2))

    def test_numerical_stability(self):
        # Should not overflow/underflow
        x = np.array([-1000.0, -1000.0])
        result = log_sum_exp(x)
        assert np.isfinite(result)
        assert np.isclose(result, -1000.0 + np.log(2))


class TestForwardAlgorithm:
    def setup_method(self):
        pi, A, B = simple_hmm()
        _, self.obs = generate_sequence(pi, A, B, T=100)
        self.log_pi = safe_log(pi)
        self.log_A  = safe_log(A)
        self.log_B_obs = safe_log(B[:, self.obs]).T   # (T, K)

    def test_returns_finite_likelihood(self):
        _, ll = forward_vectorised(self.log_pi, self.log_A, self.log_B_obs)
        assert np.isfinite(ll)
        assert ll < 0   # log-likelihood must be negative

    def test_alpha_shape(self):
        log_alpha, _ = forward_vectorised(self.log_pi, self.log_A, self.log_B_obs)
        T = len(self.obs)
        assert log_alpha.shape == (T, 2)

    def test_alpha_finite(self):
        log_alpha, _ = forward_vectorised(self.log_pi, self.log_A, self.log_B_obs)
        assert np.all(np.isfinite(log_alpha))

    def test_likelihood_increases_with_data(self):
        # Longer sequence should have lower (more negative) LL, but LL/T should stabilise
        _, ll_short = forward_vectorised(
            self.log_pi, self.log_A, self.log_B_obs[:20])
        _, ll_long  = forward_vectorised(
            self.log_pi, self.log_A, self.log_B_obs)
        # LL/T should be similar
        assert abs(ll_short / 20 - ll_long / 100) < 2.0


class TestViterbi:
    def setup_method(self):
        pi, A, B = simple_hmm()
        self.true_states, self.obs = generate_sequence(pi, A, B, T=500)
        self.log_pi    = safe_log(pi)
        self.log_A     = safe_log(A)
        self.log_B_obs = safe_log(B[:, self.obs]).T

    def test_returns_correct_length(self):
        states, _ = viterbi(self.log_pi, self.log_A, self.log_B_obs)
        assert len(states) == len(self.obs)

    def test_states_are_valid(self):
        states, _ = viterbi(self.log_pi, self.log_A, self.log_B_obs)
        assert set(states).issubset({0, 1})

    def test_log_prob_is_finite(self):
        _, log_prob = viterbi(self.log_pi, self.log_A, self.log_B_obs)
        assert np.isfinite(log_prob)

    def test_reasonable_accuracy_on_known_model(self):
        states, _ = viterbi(self.log_pi, self.log_A, self.log_B_obs)
        acc = np.mean(states == self.true_states)
        # Account for label switching
        acc = max(acc, 1 - acc)
        # With a clear 2-state model, accuracy should exceed 65%
        assert acc > 0.65, f"Viterbi accuracy too low: {acc:.3f}"


class TestBaumWelch:
    def setup_method(self):
        pi, A, B = simple_hmm()
        self.true_states, self.obs = generate_sequence(pi, A, B, T=1000, seed=7)
        self.true_pi, self.true_A, self.true_B = pi, A, B

    def test_returns_valid_params(self):
        result = baum_welch_discrete(self.obs, K=2, n_symbols=3, n_init=3, random_state=0)
        assert 'pi' in result and 'A' in result and 'B' in result

    def test_pi_sums_to_one(self):
        result = baum_welch_discrete(self.obs, K=2, n_symbols=3, n_init=3, random_state=0)
        assert np.isclose(result['pi'].sum(), 1.0, atol=1e-6)

    def test_A_rows_sum_to_one(self):
        result = baum_welch_discrete(self.obs, K=2, n_symbols=3, n_init=3, random_state=0)
        row_sums = result['A'].sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-6)

    def test_B_rows_sum_to_one(self):
        result = baum_welch_discrete(self.obs, K=2, n_symbols=3, n_init=3, random_state=0)
        row_sums = result['B'].sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-6)

    def test_log_likelihood_finite(self):
        result = baum_welch_discrete(self.obs, K=2, n_symbols=3, n_init=3, random_state=0)
        assert np.isfinite(result['log_likelihood'])

    def test_log_likelihood_negative(self):
        result = baum_welch_discrete(self.obs, K=2, n_symbols=3, n_init=3, random_state=0)
        assert result['log_likelihood'] < 0

    def test_viterbi_accuracy_after_learning(self):
        result = baum_welch_discrete(self.obs, K=2, n_symbols=3, n_iter=100, n_init=5, random_state=0)
        log_B_obs = safe_log(result['B'][:, self.obs]).T
        decoded, _ = viterbi(safe_log(result['pi']), safe_log(result['A']), log_B_obs)
        acc = np.mean(decoded == self.true_states)
        acc = max(acc, 1 - acc)
        assert acc > 0.70, f"Post-learning Viterbi accuracy too low: {acc:.3f}"

    def test_monotone_ll_across_iters(self):
        """Log-likelihood should be non-decreasing across EM iterations."""
        from hmm.hmm_core import forward_vectorised, backward, compute_posteriors, EPS
        pi = np.ones(2) / 2
        A  = np.array([[0.7, 0.3], [0.4, 0.6]])
        B  = np.array([[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]])
        lls = []

        for _ in range(10):
            log_B_obs = safe_log(B[:, self.obs[:200]]).T
            _, ll = forward_vectorised(safe_log(pi), safe_log(A), log_B_obs)
            lls.append(ll)
            log_alpha, _ = forward_vectorised(safe_log(pi), safe_log(A), log_B_obs)
            log_beta = backward(safe_log(A), log_B_obs)
            log_gamma, log_xi = compute_posteriors(log_alpha, log_beta, safe_log(A), log_B_obs, ll)
            gamma = np.exp(log_gamma); xi = np.exp(log_xi)
            pi = gamma[0] / (gamma[0].sum() + EPS)
            A_num = xi.sum(axis=0); A = A_num / (A_num.sum(axis=1, keepdims=True) + EPS)
            for v in range(3):
                B[:, v] = gamma[self.obs[:200] == v].sum(axis=0) / (gamma.sum(axis=0) + EPS)
            B = B / (B.sum(axis=1, keepdims=True) + EPS)

        # Check non-decreasing (allow tiny numerical noise)
        for i in range(1, len(lls)):
            assert lls[i] >= lls[i-1] - 1e-3, f"LL decreased at iter {i}: {lls[i-1]:.4f} → {lls[i]:.4f}"
