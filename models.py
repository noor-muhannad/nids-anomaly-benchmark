"""
The 100 models of part 2 of the list, used as anomaly detectors.

Every runnable model is fitted on BENIGN flows only and returns an anomaly
score per flow (higher = more anomalous; for density models = -log p(x)).

Status of each entry:
  run        library implementation exists and is run
  custom     no working library, written in this project (only ASH, asked for explicitly)
  duplicate  same model as another entry (name in `same_as`)
  na         not applicable to tabular flow features (images, regression, text, sequences)
  nolib      no maintained Python library
"""
import numpy as np

import config

# ============================================================== preprocessing

class Prep:
    """log1p + standardisation fitted on benign train; extra views for special distributions."""

    def fit(self, X):
        Z = np.log1p(np.clip(X, 0, None))
        self.keep = Z.std(axis=0) > 1e-9
        Z = Z[:, self.keep]
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9
        self.lo, self.hi = Z.min(0), Z.max(0)
        self.med = np.median(Z, axis=0)
        return self

    def _log(self, X):
        return np.log1p(np.clip(X, 0, None))[:, self.keep]

    def std(self, X):
        return np.clip((self._log(X) - self.mu) / self.sd, -50, 50).astype(np.float32)

    def pos(self, X):     # strictly positive, for Gamma / Exponential / Log-Normal
        return (np.clip((self._log(X) - self.lo) / (self.hi - self.lo + 1e-9), 0, 5) + 1e-3).astype(np.float32)

    def counts(self, X):  # non-negative integers, for Poisson
        return np.round(self.pos(X) * 20).astype(np.float32)

    def binary(self, X):  # Bernoulli / latent class analysis
        return (self._log(X) > self.med).astype(np.float32)


def _sub(X, n, seed=0):
    if len(X) <= n:
        return X
    return X[np.random.RandomState(seed).choice(len(X), n, replace=False)]


# ============================================================== runners (fit -> score function)
# each returns a function score(X_view) -> anomaly score; `view` picks the preprocessing

def gmm(cov="full", k=8):
    def fit(X, s):
        from sklearn.mixture import GaussianMixture
        m = GaussianMixture(k, covariance_type=cov, reg_covar=1e-3, random_state=s).fit(X)
        return lambda Z: -m.score_samples(Z)
    return fit


def bgmm(prior):
    def fit(X, s):
        from sklearn.mixture import BayesianGaussianMixture
        m = BayesianGaussianMixture(n_components=8, weight_concentration_prior_type=prior,
                                    reg_covar=1e-3, max_iter=300, random_state=s).fit(X)
        return lambda Z: -m.score_samples(Z)
    return fit


def parsimonious_gmm(X, s):
    """Model choice among sklearn's constrained covariance structures by BIC."""
    from sklearn.mixture import GaussianMixture
    best = min((GaussianMixture(8, covariance_type=c, reg_covar=1e-3, random_state=s).fit(X)
                for c in ["spherical", "diag", "tied", "full"]), key=lambda m: m.bic(X))
    return lambda Z: -best.score_samples(Z)


def student_t_mixture(X, s):
    from studenttmixture import EMStudentMixture
    A = X.astype(np.float64)
    keep = A.std(0) > 1e-6
    m = EMStudentMixture(n_components=4, random_state=s, max_iter=200, reg_covar=1e-3, n_init=2)
    m.fit(A[:, keep])
    if not getattr(m, "converged_", True) and getattr(m, "location_", None) is None:
        raise RuntimeError("Student-t mixture did not fit")
    return lambda Z: -np.asarray(m.score_samples(Z.astype(np.float64)[:, keep]))


def pome_mixture(dist_name, k=4):
    """pomegranate mixture of `dist_name` components.
    Components are initialised by k-means + per-component maximum likelihood, then refined
    with pomegranate's EM. If EM turns numerically unstable (non-finite likelihoods), the
    k-means-initialised mixture is kept and the run is marked with a note."""
    def fit(X, s):
        # Gamma MLE can break on near-constant clusters: retry once with larger jitter.
        noises = (1e-3, 1e-2) if dist_name == "Gamma" else (1e-3,)
        for i, nz in enumerate(noises):
            try:
                score = _fit(X, s, nz, strict=i < len(noises) - 1)
                if i:
                    fit.note = ((fit.note + "; ") if fit.note else "") + f"jitter raised to {nz:g}"
                return score
            except Exception:
                if i == len(noises) - 1:
                    raise

    def _fit(X, s, noise, strict=False):
        import torch
        from sklearn.cluster import KMeans
        from pomegranate.gmm import GeneralMixtureModel
        import pomegranate.distributions as D
        torch.manual_seed(s)
        rng = np.random.RandomState(s)
        keep = X.std(0) > 1e-6
        jitter = dist_name in ("Gamma", "LogNormal", "Exponential")
        prep = lambda A: (A[:, keep] + (rng.uniform(0, noise, (len(A), keep.sum())) if jitter else 0)).astype(np.float32)
        A = prep(X)
        lab = KMeans(k, n_init=3, random_state=s).fit_predict(A)
        comps, priors = [], []
        for c in range(k):
            B = A[lab == c]
            if dist_name == "Bernoulli":    # pseudo-counts: no probability exactly 0 or 1
                B = np.vstack([B, np.zeros((1, A.shape[1])), np.ones((1, A.shape[1]))]).astype(np.float32)
            if dist_name == "Poisson":      # pseudo-count: no zero rate
                B = np.vstack([B, np.ones((1, A.shape[1]))]).astype(np.float32)
            if dist_name == "LogNormal":
                d0 = A.shape[1]
                d_ = getattr(D, dist_name)(means=torch.zeros(d0), covs=torch.ones(d0),
                                           covariance_type="diag", min_cov=1e-4)
            else:
                d_ = getattr(D, dist_name)()
            d_.fit(torch.tensor(B))
            comps.append(d_); priors.append(len(B))
        priors = torch.tensor(np.array(priors) / np.sum(priors), dtype=torch.float32)
        init = GeneralMixtureModel(comps, priors=priors, verbose=False)
        ok = lambda m: bool(torch.isfinite(m.log_probability(torch.tensor(A[:2000]))).all())
        if strict and not ok(init):
            raise FloatingPointError("non-finite initial mixture")
        model, fit.note = init, None
        try:
            import copy
            em = GeneralMixtureModel(copy.deepcopy(comps), priors=priors.clone(), max_iter=100,
                                     verbose=False).fit(torch.tensor(A))
            if ok(em):
                model = em
            else:
                fit.note = "EM unstable; k-means-initialised mixture used"
        except Exception as e:
            fit.note = f"EM failed ({type(e).__name__}); k-means-initialised mixture used"
        return lambda Z: -model.log_probability(torch.tensor(prep(Z))).detach().numpy()
    fit.note = None
    return fit


def stepmix_model(measurement):
    def fit(X, s):
        from scipy.special import logsumexp
        from stepmix.stepmix import StepMix
        m = StepMix(n_components=6, measurement=measurement, verbose=0, progress_bar=0,
                    random_state=s).fit(X)
        logw = np.log(m.weights_ + 1e-300)

        def score(Z):
            ll = m._mm.log_likelihood(Z)            # (n, k) per-class log-likelihood
            return -logsumexp(ll + logw, axis=1)
        return score
    return fit


def factor_analysis(X, s):
    from sklearn.decomposition import FactorAnalysis
    m = FactorAnalysis(n_components=min(10, X.shape[1] - 1), random_state=s).fit(X)
    return lambda Z: -m.score_samples(Z)


def ppca(X, s):
    from sklearn.decomposition import PCA
    m = PCA(n_components=min(10, X.shape[1] - 1), random_state=s).fit(X)
    return lambda Z: -m.score_samples(Z)


def ica(X, s):
    from sklearn.decomposition import FastICA
    m = FastICA(n_components=min(10, X.shape[1] - 1), random_state=s, max_iter=500).fit(X)
    return lambda Z: ((Z - m.inverse_transform(m.transform(Z))) ** 2).sum(1)


def kde(kernel):
    def fit(X, s):
        from sklearn.neighbors import KernelDensity
        m = KernelDensity(kernel=kernel, bandwidth="scott").fit(_sub(X, config.KDE_TRAIN_CAP, s))
        return lambda Z: -m.score_samples(Z)
    return fit


def parzen(X, s):
    """Parzen window with a compact (Epanechnikov) window; width = 2x median distance
    to the 10th neighbour. A flow outside every window has density 0; instead of an
    infinite score it gets a large constant + its distance to the nearest training flow,
    so flows far outside the support still rank as more anomalous than flows just outside."""
    from sklearn.neighbors import KernelDensity, NearestNeighbors
    A = _sub(X, config.KDE_TRAIN_CAP, s)
    nn = NearestNeighbors(n_neighbors=11).fit(A)
    h = 2 * float(np.median(nn.kneighbors(A)[0][:, -1])) + 1e-6
    m = KernelDensity(kernel="epanechnikov", bandwidth=h).fit(A)

    def score(Z):
        sc = -m.score_samples(Z)
        out = ~np.isfinite(sc)
        if out.any():
            sc[out] = 1e6 + nn.kneighbors(Z[out], n_neighbors=1)[0][:, 0]
        return sc
    return score


def gaussian_kde_scipy(X, s):
    from scipy.stats import gaussian_kde
    A = _sub(X, config.KDE_TRAIN_CAP, s).astype(np.float64)
    A = A + np.random.RandomState(s).normal(0, 1e-3, A.shape)   # binary/constant columns -> singular covariance
    m = gaussian_kde(A.T)
    return lambda Z: -m.logpdf(Z.T.astype(np.float64))


def knn_density(X, s):
    from pyod.models.knn import KNN
    m = KNN(n_neighbors=10).fit(_sub(X, config.KDE_TRAIN_CAP, s))
    return lambda Z: m.decision_function(Z)


def adaptive_histogram(X, s):
    from pyod.models.hbos import HBOS
    m = HBOS(n_bins="auto").fit(X)
    return lambda Z: m.decision_function(Z)


def average_shifted_histogram(X, s, bins=20, shifts=5):
    """ASH (Scott 1985), per feature, combined as a product of marginals (as HBOS does).
    Written here: the only PyPI package (fastash) does not build with current numpy."""
    lo, hi = X.min(0), X.max(0)
    width = (hi - lo + 1e-9) / bins
    nf = X.shape[1]
    fine = bins * shifts                                   # fine grid of width/shifts
    edges = lo[:, None] + (hi - lo + 1e-9)[:, None] * np.arange(fine + 1)[None, :] / fine
    dens = np.zeros((nf, fine))
    w = 1 - np.abs(np.arange(1 - shifts, shifts)) / shifts  # triangular ASH weights
    for j in range(nf):
        c, _ = np.histogram(X[:, j], bins=edges[j])
        sm = np.convolve(c, w, mode="same")
        dens[j] = sm / (sm.sum() * width[j] / shifts + 1e-12)

    def score(Z):
        idx = np.clip(((Z - lo) / (hi - lo + 1e-9) * fine).astype(int), 0, fine - 1)
        p = dens[np.arange(nf)[None, :], idx]
        return -np.log(p + 1e-12).sum(1)
    return score


def vae(X, s):
    from pyod.models.vae import VAE
    m = VAE(epoch_num=config.DEEP_EPOCHS, batch_size=256, verbose=0, random_state=s,
            preprocessing=False).fit(X)
    return lambda Z: m.decision_function(Z)


def zuko_flow(name, **kw):
    def fit(X, s):
        import torch
        import zuko
        torch.manual_seed(s)
        torch.set_num_threads(1)
        d = X.shape[1]
        flow = getattr(zuko.flows, name)(features=d, **kw)
        opt = torch.optim.Adam(flow.parameters(), lr=1e-3)
        data = torch.tensor(X)
        val = data[: max(1, len(data) // 10)]
        tr = data[len(val):]
        best, best_state = np.inf, None
        for _ in range(config.DEEP_EPOCHS):
            for idx in torch.randperm(len(tr)).split(256):
                loss = -flow().log_prob(tr[idx]).mean()
                if not torch.isfinite(loss):
                    continue
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0)
                opt.step()
            with torch.no_grad():
                v = -flow().log_prob(val).mean().item()
            if np.isfinite(v) and v < best:
                best, best_state = v, {k: t.clone() for k, t in flow.state_dict().items()}
        if best_state:
            flow.load_state_dict(best_state)

        def score(Z):
            with torch.no_grad():
                out = []
                for b in torch.tensor(Z).split(4096):
                    out.append(-flow().log_prob(b).numpy())
            r = np.concatenate(out)
            return np.nan_to_num(r, nan=1e9, posinf=1e9, neginf=-1e9)
        return score
    return fit


# ============================================================== the list (exact names)
R = lambda fn, view="std": {"status": "run", "fn": fn, "view": view}
C = lambda fn, view="std": {"status": "custom", "fn": fn, "view": view}
DUP = lambda same: {"status": "duplicate", "same_as": same}
NA = lambda why: {"status": "na", "reason": why}
NOLIB = {"status": "nolib", "reason": "No maintained Python library implementation"}

IMG = "Image model (convolutional / pixel-level); not applicable to tabular flow features"
REG = "Supervised regression / conditional model; not a density for anomaly scores"
SEQ = "Sequence model; flows are scored independently in this setup"

MODELS = [
    ("Gaussian Mixture Model (GMM)", "Mixture", R(gmm())),
    ("Bayesian Gaussian Mixture (BGMM)", "Mixture", R(bgmm("dirichlet_distribution"))),
    ("Dirichlet Process GMM (DP-GMM)", "Mixture", R(bgmm("dirichlet_process"))),
    ("Variational Gaussian Mixture", "Mixture", R(bgmm("dirichlet_distribution"))),
    ("Robust Gaussian Mixture Model", "Mixture", NOLIB),
    ("Student-t Mixture Model", "Mixture", R(student_t_mixture)),
    ("Skew-Normal Mixture Model", "Mixture", NOLIB),
    ("Skew-t Mixture Model", "Mixture", NOLIB),
    ("Contaminated Gaussian Mixture Model", "Mixture", NOLIB),
    ("Parsimonious Gaussian Mixture Model", "Mixture", R(parsimonious_gmm)),
    ("Mixture of Factor Analyzers (MFA)", "Latent factor", NOLIB),
    ("Mixture of Probabilistic PCA (MPPCA)", "Latent factor", NOLIB),
    ("Mixture of Gaussian Factor Analyzers", "Latent factor", NOLIB),
    ("Mixture of Experts (MoE)", "Experts / regression", NA(REG)),
    ("Mixture of Linear Regressions", "Experts / regression", NA(REG)),
    ("Beta Mixture Model", "Non-Gaussian mixture", NOLIB),
    ("Gamma Mixture Model", "Non-Gaussian mixture", R(pome_mixture("Gamma"), "pos")),
    ("Weibull Mixture Model", "Non-Gaussian mixture", NOLIB),
    ("Log-Normal Mixture Model", "Non-Gaussian mixture", R(pome_mixture("LogNormal"), "pos")),
    ("Poisson Mixture Model", "Non-Gaussian mixture", R(pome_mixture("Poisson"), "counts")),
    ("Negative Binomial Mixture Model", "Non-Gaussian mixture", NOLIB),
    ("Binomial Mixture Model", "Non-Gaussian mixture", NOLIB),
    ("Multinomial Mixture Model", "Non-Gaussian mixture", NA("Needs categorical / count-vector data, not continuous flow features")),
    ("Bernoulli Mixture Model", "Non-Gaussian mixture", R(pome_mixture("Bernoulli"), "binary")),
    ("Dirichlet Mixture Model", "Non-Gaussian mixture", NOLIB),
    ("Exponential Mixture Model", "Non-Gaussian mixture", R(pome_mixture("Exponential"), "pos")),
    ("Laplace Mixture Model", "Non-Gaussian mixture", NOLIB),
    ("Cauchy Mixture Model", "Non-Gaussian mixture", NOLIB),
    ("Generalized Gaussian Mixture Model", "Non-Gaussian mixture", NOLIB),
    ("von Mises-Fisher Mixture Model", "Non-Gaussian mixture", NOLIB),
    ("Latent Class Analysis (LCA)", "Latent class", R(stepmix_model("binary"), "binary")),
    ("Latent Profile Analysis (LPA)", "Latent class", R(stepmix_model("gaussian_diag"))),
    ("Factor Analysis", "Latent factor", R(factor_analysis)),
    ("Probabilistic PCA (PPCA)", "Latent factor", R(ppca)),
    ("Bayesian Factor Analysis", "Latent factor", NOLIB),
    ("Independent Component Analysis (ICA)", "Latent factor", R(ica)),
    ("Probabilistic ICA", "Latent factor", NOLIB),
    ("Hidden Markov Model (HMM)", "Sequence", NA(SEQ)),
    ("Hidden Semi-Markov Model (HSMM)", "Sequence", NA(SEQ)),
    ("Latent Dirichlet Allocation (LDA)", "Topic model", NA("Topic model for word counts (text)")),
    ("Hierarchical Bayesian Models", "Bayesian nonparametric", NA("Generic model family, not one specific estimator")),
    ("Bayesian Nonparametric Mixture Models", "Bayesian nonparametric", DUP("Dirichlet Process GMM (DP-GMM)")),
    ("Indian Buffet Process (IBP)", "Bayesian nonparametric", NOLIB),
    ("Dirichlet Process Mixture Model", "Bayesian nonparametric", DUP("Dirichlet Process GMM (DP-GMM)")),
    ("Hierarchical Dirichlet Process (HDP)", "Bayesian nonparametric", NA("Grouped data / topic model (text)")),
    ("Kernel Density Estimation (KDE)", "Non-parametric density", R(kde("gaussian"))),
    ("Adaptive KDE", "Non-parametric density", NOLIB),
    ("Gaussian KDE", "Non-parametric density", R(gaussian_kde_scipy)),
    ("k-Nearest Neighbor Density Estimation", "Non-parametric density", R(knn_density)),
    ("Parzen Window Estimation", "Non-parametric density", R(parzen)),
    ("Adaptive Histogram Estimation", "Non-parametric density", R(adaptive_histogram)),
    ("Average Shifted Histogram (ASH)", "Non-parametric density", C(average_shifted_histogram)),
    ("Wavelet Density Estimation", "Non-parametric density", NOLIB),
    ("Spline Density Estimation", "Non-parametric density", NOLIB),
    ("Orthogonal Series Density Estimation", "Non-parametric density", NOLIB),
    ("Variational Autoencoder (VAE)", "Deep generative", R(vae)),
    ("Gaussian Mixture VAE (GMVAE)", "Deep generative", NOLIB),
    ("Variational Mixture of Experts", "Deep generative", NOLIB),
    ("Normalizing Flows", "Normalizing flow", DUP("Masked Autoregressive Flow (MAF)")),
    ("RealNVP", "Normalizing flow", R(zuko_flow("RealNVP", transforms=4))),
    ("Glow", "Normalizing flow", NA(IMG)),
    ("Masked Autoregressive Flow (MAF)", "Normalizing flow", R(zuko_flow("MAF", transforms=4))),
    ("Inverse Autoregressive Flow (IAF)", "Normalizing flow", NA("Built for fast sampling; evaluating the density of observed flows needs a slow inversion, no library support")),
    ("Neural Autoregressive Flow (NAF)", "Normalizing flow", R(zuko_flow("NAF", transforms=2))),
    ("Neural Spline Flows", "Normalizing flow", R(zuko_flow("NSF", transforms=4))),
    ("MADE", "Autoregressive", R(zuko_flow("MAF", transforms=1))),
    ("NADE", "Autoregressive", NOLIB),
    ("PixelCNN", "Autoregressive", NA(IMG)),
    ("PixelRNN", "Autoregressive", NA(IMG)),
    ("Diffusion Probabilistic Models", "Deep generative", NA(IMG)),
    ("Model-Based Clustering (MBC)", "Mixture (synonym)", DUP("Gaussian Mixture Model (GMM)")),
    ("EM Clustering", "Mixture (synonym)", DUP("Gaussian Mixture Model (GMM)")),
    ("Mixture Model Clustering", "Mixture (synonym)", DUP("Gaussian Mixture Model (GMM)")),
    ("Bayesian Model-Based Clustering", "Mixture (synonym)", DUP("Bayesian Gaussian Mixture (BGMM)")),
    ("Hierarchical Mixture Models", "Mixture", NOLIB),
    ("Mixture of Factor Analyzers Clustering", "Mixture (synonym)", DUP("Mixture of Factor Analyzers (MFA)")),
    ("Mixture of Probabilistic PCA Clustering", "Mixture (synonym)", DUP("Mixture of Probabilistic PCA (MPPCA)")),
    ("Latent Class Clustering", "Mixture (synonym)", DUP("Latent Class Analysis (LCA)")),
    ("Finite Mixture Models", "Mixture (synonym)", DUP("Gaussian Mixture Model (GMM)")),
    ("Infinite Mixture Models", "Mixture (synonym)", DUP("Dirichlet Process GMM (DP-GMM)")),
    ("Mixture of Student-t Distributions", "Mixture (synonym)", DUP("Student-t Mixture Model")),
    ("Mixture of Skewed Distributions", "Mixture", NOLIB),
    ("Mixture of Factor Analyzers with Experts", "Experts / regression", NA(REG)),
    ("Mixture of Probabilistic Experts", "Experts / regression", NA(REG)),
    ("Mixture of Hidden Markov Models", "Sequence", NA(SEQ)),
    ("Switching Gaussian Mixture Models", "Sequence", NA(SEQ)),
    ("Switching Linear Dynamical Systems", "Sequence", NA(SEQ)),
    ("Gaussian Mixture Regression", "Experts / regression", NA(REG)),
    ("Mixture of Regressions", "Experts / regression", DUP("Mixture of Linear Regressions")),
    ("Mixture of Conditional Distributions", "Experts / regression", NA(REG)),
    ("Mixture of Copulas", "Copula", NOLIB),
    ("Copula Mixture Models", "Copula", NOLIB),
    ("Hierarchical Gaussian Mixture Models", "Mixture", NOLIB),
    ("Dynamic Gaussian Mixture Models", "Sequence", NA(SEQ)),
    ("Online Gaussian Mixture Models", "Mixture", NOLIB),
    ("Streaming Gaussian Mixture Models", "Mixture", NOLIB),
    ("Growing Gaussian Mixture Models", "Mixture", NOLIB),
    ("Infinite Gaussian Mixture Models", "Mixture (synonym)", DUP("Dirichlet Process GMM (DP-GMM)")),
    ("Nonparametric Gaussian Mixture Models", "Mixture (synonym)", DUP("Dirichlet Process GMM (DP-GMM)")),
    ("Robust Bayesian Mixture Models", "Mixture", NOLIB),
]

BY_NAME = {n: (n, f, spec) for n, f, spec in MODELS}
assert len(MODELS) == 100, len(MODELS)
