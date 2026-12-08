"""
Custom Distribution Definitions
================================

Create your own probability distributions by extending
the distfit-pro framework.

Use Case:
---------
You need a distribution not in the standard library,
or want to add domain-specific constraints.

Author: Ali Sadeghi Aghili
"""

import numpy as np
from scipy import stats
from distfit_pro.core.base import ContinuousDistribution, DistributionInfo

print("═" * 70)
print("🔧 CUSTOM DISTRIBUTION DEFINITIONS")
print("═" * 70)


# ============================================================================
# EXAMPLE 1: Simple Custom Distribution (Truncated Normal)
# ============================================================================

print("\n" + "─" * 70)
print("Example 1: Truncated Normal (0-100 range)\n")

class TruncatedNormal(ContinuousDistribution):
    """
    Normal distribution truncated to [0, 100].
    Useful for scores, percentages, etc.
    """
    
    def __init__(self):
        super().__init__()
        # Bounds
        self.lower = 0
        self.upper = 100
        # scipy distribution used by the base-class pdf/cdf/ppf machinery
        # (parameters are passed via _get_scipy_params, not frozen)
        self._scipy_dist = stats.truncnorm
    
    @property
    def info(self) -> DistributionInfo:
        return DistributionInfo(
            name='truncnorm',
            scipy_name='truncnorm',
            display_name='Truncated Normal',
            description='Normal distribution bounded to [0, 100]',
            parameters=['loc', 'scale'],
            support='[0, 100]',
            is_discrete=False,
            has_shape_params=False
        )
    
    def _fit_mle(self, data: np.ndarray, **kwargs):
        """Maximum likelihood estimation"""
        # Ensure data in range
        if np.any(data < self.lower) or np.any(data > self.upper):
            raise ValueError(f"Data must be in [{self.lower}, {self.upper}]")
        
        # Use scipy's truncnorm
        # Convert bounds to standardized form
        loc_init = np.mean(data)
        scale_init = np.std(data)
        
        a = (self.lower - loc_init) / scale_init
        b = (self.upper - loc_init) / scale_init
        
        # Fit (location/scale estimated from the moment-based starting point)
        _, _, loc, scale = stats.truncnorm.fit(
            data, a, b, floc=loc_init, fscale=scale_init
        )
        
        self._params = {'loc': loc, 'scale': scale}
    
    def _fit_mom(self, data: np.ndarray, **kwargs):
        """Method of moments"""
        # Simple: use sample moments
        loc = np.mean(data)
        scale = np.std(data)
        
        self._params = {'loc': loc, 'scale': scale}
    
    def _get_scipy_params(self) -> dict:
        """Convert params to scipy format"""
        loc = self._params['loc']
        scale = self._params['scale']
        a = (self.lower - loc) / scale
        b = (self.upper - loc) / scale
        return {'a': a, 'b': b, 'loc': loc, 'scale': scale}


# Test it
print("Creating test data (exam scores 0-100):")
scores = np.clip(np.random.normal(75, 12, 300), 0, 100)
print(f"  n={len(scores)}, mean={scores.mean():.1f}, std={scores.std():.1f}\n")

# Fit custom distribution
dist = TruncatedNormal()
dist.fit(scores)

print("Fitted Truncated Normal:")
print(dist.summary())

print("\n✓ Custom distribution works!")
print(f"  P(score > 85): {(1 - dist.cdf(85))*100:.1f}%")


# ============================================================================
# EXAMPLE 2: Mixture Distribution (Two Normals)
# ============================================================================

print("\n" + "═" * 70)
print("Example 2: Gaussian Mixture (2 Components)\n")

class GaussianMixture2(ContinuousDistribution):
    """
    Mixture of two normal distributions.
    Good for bimodal data (two subpopulations).
    """
    
    def __init__(self):
        super().__init__()
        self._scipy_dist = None
        
    @property
    def info(self) -> DistributionInfo:
        return DistributionInfo(
            name='gaussmix2',
            scipy_name='custom',
            display_name='Gaussian Mixture (2)',
            description='Mixture of two normal distributions',
            parameters=['w', 'mu1', 'sigma1', 'mu2', 'sigma2'],
            support='(-inf, inf)',
            is_discrete=False,
            has_shape_params=True
        )
    
    def _fit_mle(self, data: np.ndarray, **kwargs):
        """Simple EM algorithm (simplified for demo)"""
        from scipy.stats import norm
        
        # Initialize with k-means-style split
        median = np.median(data)
        cluster1 = data[data < median]
        cluster2 = data[data >= median]
        
        # Initial estimates
        mu1 = np.mean(cluster1)
        sigma1 = np.std(cluster1)
        mu2 = np.mean(cluster2)
        sigma2 = np.std(cluster2)
        w = len(cluster1) / len(data)
        
        # Simple EM (few iterations for demo)
        for _ in range(10):
            # E-step: assign responsibilities
            p1 = w * norm.pdf(data, mu1, sigma1)
            p2 = (1-w) * norm.pdf(data, mu2, sigma2)
            resp1 = p1 / (p1 + p2 + 1e-10)
            resp2 = 1 - resp1
            
            # M-step: update parameters
            w = np.mean(resp1)
            mu1 = np.sum(resp1 * data) / np.sum(resp1)
            mu2 = np.sum(resp2 * data) / np.sum(resp2)
            sigma1 = np.sqrt(np.sum(resp1 * (data - mu1)**2) / np.sum(resp1))
            sigma2 = np.sqrt(np.sum(resp2 * (data - mu2)**2) / np.sum(resp2))
        
        self._params = {
            'w': w,
            'mu1': mu1,
            'sigma1': sigma1,
            'mu2': mu2,
            'sigma2': sigma2
        }
    
    def _fit_mom(self, data: np.ndarray, **kwargs):
        """Fallback to MLE"""
        self._fit_mle(data, **kwargs)
    
    def _get_scipy_params(self) -> dict:
        """Not using scipy here"""
        return {}
    
    def pdf(self, x: np.ndarray) -> np.ndarray:
        """Custom PDF calculation"""
        from scipy.stats import norm
        x = np.asarray(x)
        p = self._params
        pdf1 = norm.pdf(x, p['mu1'], p['sigma1'])
        pdf2 = norm.pdf(x, p['mu2'], p['sigma2'])
        return p['w'] * pdf1 + (1 - p['w']) * pdf2
    
    def cdf(self, x: np.ndarray) -> np.ndarray:
        """Custom CDF calculation"""
        from scipy.stats import norm
        x = np.asarray(x)
        p = self._params
        cdf1 = norm.cdf(x, p['mu1'], p['sigma1'])
        cdf2 = norm.cdf(x, p['mu2'], p['sigma2'])
        return p['w'] * cdf1 + (1 - p['w']) * cdf2
    
    def mean(self) -> float:
        """Weighted mean"""
        p = self._params
        return p['w'] * p['mu1'] + (1 - p['w']) * p['mu2']


# Test with bimodal data
print("Creating bimodal data (two customer segments):")
# Segment 1: Low spenders
seg1 = np.random.normal(20, 5, 400)
# Segment 2: High spenders
seg2 = np.random.normal(80, 10, 100)
spending = np.concatenate([seg1, seg2])

print(f"  Total customers: {len(spending)}")
print(f"  Overall mean: ${spending.mean():.2f}\n")

# Fit mixture
mix = GaussianMixture2()
mix.fit(spending)

print("Fitted Mixture:")
for param, value in mix.params.items():
    print(f"  {param:10s} = {value:8.3f}")

print(f"\n✓ Discovered two segments!")
print(f"  Segment 1: {mix.params['w']*100:.1f}% at ${mix.params['mu1']:.2f}")
print(f"  Segment 2: {(1-mix.params['w'])*100:.1f}% at ${mix.params['mu2']:.2f}")


# ============================================================================
# EXAMPLE 3: Distribution with Constraints
# ============================================================================

print("\n" + "═" * 70)
print("Example 3: Constrained Gamma (shape >= 1)\n")

class ConstrainedGamma(ContinuousDistribution):
    """
    Gamma distribution with shape >= 1.
    Ensures unimodal distribution (mode at x > 0).
    """
    
    def __init__(self):
        super().__init__()
        self._scipy_dist = stats.gamma
    
    @property
    def info(self) -> DistributionInfo:
        return DistributionInfo(
            name='gamma_constrained',
            scipy_name='gamma',
            display_name='Gamma (shape≥1)',
            description='Gamma with unimodal constraint',
            parameters=['alpha', 'beta'],
            support='(0, inf)',
            is_discrete=False,
            has_shape_params=True
        )
    
    def _fit_mle(self, data: np.ndarray, **kwargs):
        """MLE with constraint"""
        # Standard gamma fit
        shape, loc, scale = stats.gamma.fit(data, floc=0)
        
        # Enforce constraint
        shape = max(shape, 1.0)
        
        self._params = {'alpha': shape, 'beta': scale}
    
    def _fit_mom(self, data: np.ndarray, **kwargs):
        """Method of moments with constraint"""
        mean = np.mean(data)
        var = np.var(data)
        
        # MoM estimates
        scale = var / mean
        shape = mean / scale
        
        # Enforce constraint
        shape = max(shape, 1.0)
        scale = mean / shape  # Adjust scale
        
        self._params = {'alpha': shape, 'beta': scale}
    
    def _get_scipy_params(self) -> dict:
        return {'a': self._params['alpha'], 'scale': self._params['beta']}


print("Testing constrained Gamma:")
data = np.random.gamma(2.5, 3, 300)

dist = ConstrainedGamma()
dist.fit(data)

print(f"\n  Shape (α): {dist.params['alpha']:.3f}  (guaranteed ≥ 1.0)")
print(f"  Scale (β): {dist.params['beta']:.3f}")
print(f"\n✓ Constraint enforced!")


# ============================================================================
# KEY TAKEAWAYS
# ============================================================================

print("\n" + "═" * 70)
print("🎓 KEY TAKEAWAYS")
print("═" * 70)
print("""
1. CUSTOM DISTRIBUTION STRUCTURE:
   - Inherit from ContinuousDistribution or DiscreteDistribution
   - Implement: info, _fit_mle(), _fit_mom(), _get_scipy_params()
   - Optionally override: pdf(), cdf(), mean(), etc.

2. USE CASES FOR CUSTOM DISTRIBUTIONS:
   - Truncated/bounded versions of standard distributions
   - Mixture models (multiple subpopulations)
   - Domain-specific constraints (physics, business rules)
   - Distributions not in scipy

3. TIPS:
   - Leverage scipy for standard components
   - Keep _fit_mle() robust (handle edge cases)
   - Provide good initial estimates for optimization
   - Test with synthetic data first

4. WHEN NOT TO CUSTOMIZE:
   - Standard distribution already exists → use it!
   - Need quick solution → use DistributionFitter with standard set
   - Complexity not justified → try simpler alternatives first

5. NEXT STEPS:
   - See scipy.stats documentation for distribution templates
   - See examples/02_advanced/ for mixture models
   - Consider contributing useful distributions back to distfit-pro!
""")
