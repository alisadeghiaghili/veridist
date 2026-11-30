"""Independent reference helpers for the Veridist quality audit.

These helpers wrap **scipy.stats** (a fully independent, battle-tested
implementation) so the audit can cross-check Veridist's CDF/SF/PPF, MLE fits,
AIC/BIC and the exact exponential confidence interval against a second oracle.
scipy is NOT a runtime dependency of Veridist; it is used here only by the
audit's own tests. Every mapping from Veridist's canonical parameter names to
scipy's is documented inline so the reference is auditable.

Veridist canonical params -> scipy family:
    normal(mu, sigma)                 -> scipy.stats.norm(loc=mu, scale=sigma)
    gamma(shape, scale)               -> scipy.stats.gamma(a=shape, scale=scale)
    weibull_min(shape, scale)         -> scipy.stats.weibull_min(c=shape, scale=scale)
    lognormal(mu_log, sigma_log)      -> scipy.stats.lognorm(s=sigma_log, scale=exp(mu_log))
    gumbel_right(location, scale)     -> scipy.stats.gumbel_r(loc=location, scale=scale)
    exponential(rate)                 -> scipy.stats.expon(scale=1/rate)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy import stats


# --------------------------------------------------------------------------- scipy handles

def scipy_family(family: str) -> stats.rv_continuous:
    """Return a *prototype* (unparametrized) scipy distribution for a Veridist family id."""
    table = {
        "normal": stats.norm,
        "gamma": stats.gamma,
        "weibull_min": stats.weibull_min,
        "lognormal": stats.lognorm,
        "gumbel_right": stats.gumbel_r,
        "exponential": stats.expon,
    }
    if family not in table:
        raise KeyError(f"no scipy mapping for family {family!r}")
    return table[family]


def scipy_params(family: str, params: Mapping[str, float]) -> dict[str, float]:
    """Map Veridist canonical parameters to the kwargs scipy's parametrization needs."""
    p = {k: float(v) for k, v in params.items()}
    if family == "normal":
        return {"loc": p["mu"], "scale": p["sigma"]}
    if family == "gamma":
        return {"a": p["shape"], "scale": p["scale"]}
    if family == "weibull_min":
        return {"c": p["shape"], "scale": p["scale"]}
    if family == "lognormal":
        # lognorm(s, scale) = lognormal(mu=ln(scale), sigma=s); Veridist uses mu_log.
        return {"s": p["sigma_log"], "scale": float(np.exp(p["mu_log"]))}
    if family == "gumbel_right":
        return {"loc": p["location"], "scale": p["scale"]}
    if family == "exponential":
        return {"scale": 1.0 / p["rate"]}
    raise KeyError(family)


@dataclass(frozen=True)
class SciPyRef:
    """A parametrized scipy distribution plus the Veridist family label."""
    family: str
    dist: stats.rv_frozen

    @classmethod
    def of(cls, family: str, params: Mapping[str, float]) -> "SciPyRef":
        proto = scipy_family(family)
        return cls(family, proto(**scipy_params(family, params)))

    def cdf(self, x):
        return self.dist.cdf(x)

    def sf(self, x):
        return self.dist.sf(x)

    def ppf(self, q):
        return self.dist.ppf(q)

    def pdf(self, x):
        return self.dist.pdf(x)

    def logpdf(self, x):
        return self.dist.logpdf(x)


# --------------------------------------------------------------------------- MLE cross-check

def fit_scipy_mle(family: str, data: np.ndarray) -> Mapping[str, float]:
    """Estimate Veridist's canonical parameters from ``data`` using scipy MLE.

    Returns a dict keyed by Veridist canonical parameter names, so it can be
    compared directly to a Veridist ``FitSuccess.parameters``.
    """
    data = np.asarray(data, dtype=np.float64)
    proto = scipy_family(family)
    if family == "normal":
        loc, scale = proto.fit(data)
        return {"mu": loc, "sigma": scale}
    if family == "gamma":
        a, loc, scale = proto.fit(data, floc=0.0)
        return {"shape": a, "scale": scale}
    if family == "weibull_min":
        c, loc, scale = proto.fit(data, floc=0.0)
        return {"shape": c, "scale": scale}
    if family == "lognormal":
        s, loc, scale = proto.fit(data, floc=0.0)
        return {"mu_log": float(np.log(scale)), "sigma_log": s}
    if family == "gumbel_right":
        loc, scale = proto.fit(data)
        return {"location": loc, "scale": scale}
    if family == "exponential":
        loc, scale = proto.fit(data, floc=0.0)
        return {"rate": 1.0 / scale}
    raise KeyError(family)


# --------------------------------------------------------------------------- information criteria

def aic_bic(log_likelihood: float, n: int, k: int) -> tuple[float, float]:
    """AIC = -2 lnL + 2k ; BIC = -2 lnL + k ln n  (the standard definitions)."""
    return -2.0 * log_likelihood + 2.0 * k, -2.0 * log_likelihood + k * np.log(n)


def exponential_chi2_rate_ci(total_time: float, events: int, level: float = 0.95) -> tuple[float, float]:
    """Exact CI for the exponential rate from the chi-square pivot.

    For uncensored exponential data, 2 * rate * T ~ chi2(2*events), so
    rate in [chi2(p_lo, 2r)/(2T), chi2(p_hi, 2r)/(2T)].
    """
    tail = 0.5 * (1.0 - level)
    lo = stats.chi2.ppf(tail, 2 * events) / (2.0 * total_time)
    hi = stats.chi2.ppf(1.0 - tail, 2 * events) / (2.0 * total_time)
    return float(lo), float(hi)


# --------------------------------------------------------------------------- EDF statistics (independent)

def ks_statistic(fitted_cdf_values: np.ndarray) -> float:
    """KS statistic from the fitted-CDF values at the ordered observations.

    D = max_i max(i/n - F_i, F_i - (i-1)/n).
    """
    f = np.asarray(fitted_cdf_values, dtype=np.float64)
    n = f.size
    i = np.arange(1, n + 1)
    d = np.max(np.maximum(i / n - f, f - (i - 1) / n))
    return float(d)


def wald_positive_ci(estimate: float, se: float, level: float = 0.95) -> tuple[float, float]:
    """Two-sided log-scale Wald interval for a positive parameter (Veridist's convention)."""
    z = stats.norm.ppf(0.5 * (1.0 + level))
    f = np.exp(z * se / estimate)
    return float(estimate / f), float(estimate * f)
