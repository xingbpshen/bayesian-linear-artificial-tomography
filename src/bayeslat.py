"""BayesLAT: a Bayesian conditional logit on the scores of every layer, combined by Bayesian model averaging.

For layer l, the scores of a task are centered within the task and divided by sigma_l (the root mean square of the
centered scores in the labeled set). Model M_l is
    p(y_t = k | alpha, M_l) = softmax_k(alpha * z~_{t,k}),   alpha ~ N(0, tau^2).
The posterior of alpha is approximated by a Laplace approximation (Newton's method for the mode), tau is chosen per
layer by maximizing the Laplace evidence over 17 values in [1e-1, 1e3], and the layers are averaged with weights
proportional to their evidence. The posterior predictive of each layer is computed by Monte Carlo with 256 samples.

The fitting code is written for d-dimensional features whose span is covered by the training data; BayesLAT
uses d = 1.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, softmax

from selectlat import layer_scores

TAUS = np.logspace(-1, 3, 17)


def center_groups(groups):
    return [X - X.mean(axis=0, keepdims=True) for X in groups]


@dataclass
class LaplaceFit:
    U: np.ndarray        # (d, r) orthonormal basis of the span of the training features (r = d = 1 for BayesLAT)
    gamma: np.ndarray    # (r,) posterior mode of the coefficients in this basis
    cov: np.ndarray      # (r, r) posterior covariance
    tau: float
    log_evidence: float

    def mean_scores(self, X):
        """Scores of one centered, scaled task X (K, d) at the posterior mode."""
        return X @ self.U @ self.gamma

    def predict_proba(self, X, n_samples=256):
        """Posterior predictive probability that each candidate is the correct one.

        The integral over the posterior is approximated by Monte Carlo with n_samples draws of the candidates' scores
        from their Gaussian posterior (for BayesLAT, equivalent to drawing alpha). The seed is fixed, but the
        eigendecomposition used by numpy to draw from a rank-one covariance can return the eigenvector with either
        sign, so repeated runs can differ slightly (see the README).
        """
        Z = X @ self.U
        mean = Z @ self.gamma
        # The second term covers feature directions outside the training span; it is zero for d = 1 up to rounding.
        cov = Z @ self.cov @ Z.T + self.tau ** 2 * (X @ X.T - Z @ Z.T)
        cov = (cov + cov.T) / 2 + 1e-9 * np.eye(len(mean))
        rng = np.random.default_rng(0)
        S = rng.multivariate_normal(mean, cov, size=n_samples, method="eigh")
        return softmax(S, axis=1).mean(axis=0)


def fit_laplace(groups, labels, tau, max_iter=50, tol=1e-8):
    """groups: list of centered, scaled (K_t, d) arrays; labels: index of the correct candidate of each task."""
    A = np.concatenate(groups)
    u, s, _ = np.linalg.svd(A.T, full_matrices=False)
    U = u[:, s > s.max() * 1e-8]
    Zs = [X @ U for X in groups]
    r = U.shape[1]

    gamma = np.zeros(r)
    for _ in range(max_iter):  # Newton's method for the posterior mode
        grad = -gamma / tau ** 2
        H = np.eye(r) / tau ** 2
        for Z, y in zip(Zs, labels):
            p = softmax(Z @ gamma)
            e = np.zeros_like(p)
            e[y] = 1.0
            grad += Z.T @ (e - p)
            H += Z.T @ (np.diag(p) - np.outer(p, p)) @ Z
        step = np.linalg.solve(H, grad)
        gamma += step
        if np.max(np.abs(step)) < tol:
            break

    loglik, A_data = 0.0, np.zeros((r, r))  # A_data is the observed information
    for Z, y in zip(Zs, labels):
        s_ = Z @ gamma
        loglik += s_[y] - logsumexp(s_)
        p = softmax(s_)
        A_data += Z.T @ (np.diag(p) - np.outer(p, p)) @ Z
    _, logdet = np.linalg.slogdet(np.eye(r) + tau ** 2 * A_data)
    log_evidence = loglik - gamma @ gamma / (2 * tau ** 2) - 0.5 * logdet
    cov = np.linalg.inv(A_data + np.eye(r) / tau ** 2)
    return LaplaceFit(U=U, gamma=gamma, cov=cov, tau=tau, log_evidence=log_evidence)


def fit_evidence(groups, labels, taus=TAUS):
    """Choose tau by maximizing the Laplace evidence over the grid."""
    best = None
    for tau in taus:
        f = fit_laplace(groups, labels, tau)
        if best is None or f.log_evidence > best.log_evidence:
            best = f
    return best


def scaled_scores(groups, layer, direction, scale=None):
    """Centered scores of one layer divided by sigma_l; sigma_l is computed on the labeled set when scale is None."""
    G = center_groups([s[:, None] for s in layer_scores(groups, layer, direction)])
    if scale is None:
        scale = np.sqrt(np.mean(np.concatenate([np.sum(X ** 2, axis=1) for X in G])))
    return [X / scale for X in G], scale


def fit_layers(train, hidden_layers, dirs):
    """Per-layer Bayesian conditional logit: {layer: (LaplaceFit, sigma_l)}."""
    fits = {}
    for l in hidden_layers:
        G, scale = scaled_scores(train, l, dirs[l])
        fits[l] = (fit_evidence(G, train.correct_indices()), scale)
    return fits


def bayeslat_predictor(fits, hidden_layers, dirs, single_layer=False):
    """BayesLAT, or BayesLAT (single layer) that keeps only the layer with the highest evidence.

    Returns a function that maps Groups to a list of probability vectors, and the layer weights w_l.
    """
    log_ev = np.array([fits[l][0].log_evidence for l in hidden_layers])
    if single_layer:
        w = (np.arange(len(hidden_layers)) == int(np.argmax(log_ev))).astype(float)
    else:
        w = np.exp(log_ev - log_ev.max())
    w /= w.sum()
    keep = [(l, wl) for l, wl in zip(hidden_layers, w) if wl > 1e-4]  # layers with negligible weight are skipped
    wsum = sum(wl for _, wl in keep)

    def predict(groups):
        per = {l: [fits[l][0].predict_proba(X) for X in scaled_scores(groups, l, dirs[l], fits[l][1])[0]]
               for l, _ in keep}
        return [sum(wl * per[l][t] for l, wl in keep) / wsum for t in range(len(groups.states))]
    return predict, dict(zip(hidden_layers, w))


def selectlat_t_predictor(train, layer, direction):
    """SelectLAT+T: the layer and direction of SelectLAT with one temperature fitted on the labeled set.

    A prior scale of 1e3 makes the posterior mode the maximum-likelihood estimate; probabilities are the softmax of
    the scores at that mode (no posterior averaging).
    """
    G, scale = scaled_scores(train, layer, direction)
    fit = fit_laplace(G, train.correct_indices(), tau=1e3)
    return lambda groups: [softmax(fit.mean_scores(X))
                           for X in scaled_scores(groups, layer, direction, scale)[0]]
