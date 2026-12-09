"""
Goodness of Fit Testing
========================

Validate that your chosen distribution actually fits the data well.
Use statistical tests and visual diagnostics.

Use Case:
---------
You've selected a distribution. Before using it for decisions,
verify it's a good fit using hypothesis tests and diagnostics.

Author: Ali Sadeghi Aghili
"""

import numpy as np
from scipy import stats
from distfit_pro import get_distribution, PoissonDistribution

print("═" * 70)
print("✅ GOODNESS OF FIT TESTING")
print("═" * 70)


# ============================================================================
# EXAMPLE 1: AIC/BIC Comparison
# ============================================================================

print("\n" + "─" * 70)
print("Example 1: AIC/BIC Model Selection\n")

# Revenue data (right-skewed)
np.random.seed(42)
revenue = np.random.lognormal(mean=10, sigma=0.8, size=500)

print(f"Data: {len(revenue)} observations")
print(f"Mean: ${revenue.mean():.2f}\n")

# Fit candidates
candidates = ['normal', 'lognormal', 'gamma']
results = {}

for name in candidates:
    dist = get_distribution(name)
    dist.fit(revenue)
    
    results[name] = {
        'aic': dist.aic(),
        'bic': dist.bic(),
        'll': dist.log_likelihood()
    }

print("Model Comparison:\n")
print(f"{'Distribution':<15} {'AIC':>10} {'BIC':>10} {'Log-Lik':>10}")
print("─" * 50)

for name, metrics in sorted(results.items(), key=lambda x: x[1]['aic']):
    print(f"{name:<15} {metrics['aic']:>10.2f} {metrics['bic']:>10.2f} {metrics['ll']:>10.2f}")

best = min(results.items(), key=lambda x: x[1]['aic'])[0]
print(f"\n✓ Best by AIC: {best}")

# Interpretation
aic_diff = results['normal']['aic'] - results[best]['aic']
if aic_diff < 2:
    print("  → Models essentially equivalent")
elif aic_diff < 10:
    print(f"  → {best} clearly better (ΔAIC = {aic_diff:.1f})")
else:
    print(f"  → {best} much better (ΔAIC = {aic_diff:.1f})")


# ============================================================================
# EXAMPLE 2: Kolmogorov-Smirnov Test
# ============================================================================

print("\n" + "═" * 70)
print("Example 2: Kolmogorov-Smirnov Test\n")

# Test data (truly normal)
data_normal = np.random.normal(50, 10, 300)

# Fit normal
dist_normal = get_distribution('normal')
dist_normal.fit(data_normal)

# KS test
ks_stat, ks_pval = stats.kstest(
    data_normal,
    lambda x: dist_normal.cdf(x)
)

print(f"Normal distribution fit to normal data:")
print(f"  KS statistic: {ks_stat:.4f}")
print(f"  p-value:      {ks_pval:.4f}\n")

if ks_pval > 0.05:
    print("✓ Cannot reject H₀: Data consistent with fitted distribution")
    print("  (Good fit!)")
else:
    print("✗ Reject H₀: Data inconsistent with fitted distribution")
    print("  (Poor fit - try another distribution)")

# Try fitting wrong distribution
print("\nTrying exponential on same data (should fail):")
dist_exp = get_distribution('exponential')
# Exponential needs positive data
data_positive = data_normal - data_normal.min() + 1
dist_exp.fit(data_positive)

ks_stat2, ks_pval2 = stats.kstest(
    data_positive,
    lambda x: dist_exp.cdf(x)
)

print(f"  KS statistic: {ks_stat2:.4f}")
print(f"  p-value:      {ks_pval2:.4f}\n")

if ks_pval2 < 0.05:
    print("✗ Poor fit detected! (as expected)")


# ============================================================================
# EXAMPLE 3: Chi-Square Goodness of Fit
# ============================================================================

print("\n" + "═" * 70)
print("Example 3: Chi-Square Test (Binned Data)\n")

# Count data (Poisson)
counts = np.random.poisson(lam=5, size=400)

print(f"Data: {len(counts)} observations")
print(f"Mean count: {counts.mean():.2f}\n")

# Fit Poisson
dist_poisson = PoissonDistribution()
dist_poisson.fit(counts)

print(f"Fitted λ: {dist_poisson.params['mu']:.3f}\n")

# Chi-square test
# Bin the data
bins = np.arange(0, counts.max() + 2)
obs_freq, _ = np.histogram(counts, bins=bins)

# Expected frequencies
exp_freq = []
for i in range(len(bins) - 1):
    p_bin = dist_poisson.cdf(bins[i+1]) - dist_poisson.cdf(bins[i])
    exp_freq.append(p_bin * len(counts))

exp_freq = np.array(exp_freq)

# Combine bins with < 5 expected
mask = exp_freq >= 5
obs_combined = obs_freq[mask]
exp_combined = exp_freq[mask]

# Chi-square statistic
chi2_stat = np.sum((obs_combined - exp_combined)**2 / exp_combined)
df = len(obs_combined) - 1 - 1  # bins - 1 - num_params
chi2_pval = 1 - stats.chi2.cdf(chi2_stat, df)

print(f"Chi-square test:")
print(f"  χ² statistic: {chi2_stat:.3f}")
print(f"  df:           {df}")
print(f"  p-value:      {chi2_pval:.4f}\n")

if chi2_pval > 0.05:
    print("✓ Good fit (cannot reject H₀)")
else:
    print("✗ Poor fit (reject H₀)")


# ============================================================================
# EXAMPLE 4: Q-Q Plot Analysis
# ============================================================================

try:
    import matplotlib.pyplot as plt
    
    print("\n" + "═" * 70)
    print("Example 4: Q-Q Plot Visual Diagnostic\n")
    
    # Good fit example
    data_gamma = np.random.gamma(3, 2, 500)
    dist_gamma = get_distribution('gamma')
    dist_gamma.fit(data_gamma)
    
    # Create Q-Q plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Q-Q plot
    sorted_data = np.sort(data_gamma)
    n = len(sorted_data)
    theoretical_quantiles = dist_gamma.ppf(np.linspace(0.01, 0.99, n))
    
    ax1.scatter(theoretical_quantiles, sorted_data, alpha=0.5, s=20)
    ax1.plot([sorted_data.min(), sorted_data.max()], 
             [sorted_data.min(), sorted_data.max()], 
             'r--', lw=2, label='Perfect fit')
    ax1.set_xlabel('Theoretical Quantiles')
    ax1.set_ylabel('Sample Quantiles')
    ax1.set_title('Q-Q Plot: Gamma Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Histogram with PDF overlay
    ax2.hist(data_gamma, bins=30, density=True, alpha=0.6, label='Data')
    x_range = np.linspace(data_gamma.min(), data_gamma.max(), 200)
    ax2.plot(x_range, dist_gamma.pdf(x_range), 'r-', lw=2, label='Fitted PDF')
    ax2.set_xlabel('Value')
    ax2.set_ylabel('Density')
    ax2.set_title('Histogram vs Fitted Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    print("✓ Q-Q plot created")
    print("  • Points near red line → Good fit")
    print("  • Systematic deviation → Poor fit")
    print("  Close window to continue...")
    plt.show()
    
except ImportError:
    print("\n⚠️  matplotlib not available - skipping Q-Q plot")


# ============================================================================
# EXAMPLE 5: Residual Analysis
# ============================================================================

print("\n" + "═" * 70)
print("Example 5: Residual Analysis\n")

# Fit data
data = np.random.weibull(2, 400) * 10
dist = get_distribution('weibull')
dist.fit(data)

# Calculate residuals (probability integral transform)
# Should be uniform [0, 1] if good fit
pit_values = dist.cdf(data)

print(f"PIT (Probability Integral Transform) Analysis:\n")

# Test uniformity with KS test
ks_stat, ks_pval = stats.kstest(pit_values, 'uniform')
print(f"  KS test for uniformity:")
print(f"    Statistic: {ks_stat:.4f}")
print(f"    p-value:   {ks_pval:.4f}\n")

if ks_pval > 0.05:
    print("✓ PIT values are uniform → Good fit")
else:
    print("✗ PIT values not uniform → Poor fit")

# Check for patterns
print(f"\n  PIT summary statistics:")
print(f"    Mean:     {pit_values.mean():.3f}  (should be ≈0.5)")
print(f"    Std:      {pit_values.std():.3f}  (should be ≈0.289)")
print(f"    Skewness: {stats.skew(pit_values):.3f}  (should be ≈0)")


# ============================================================================
# EXAMPLE 6: Practical Decision Framework
# ============================================================================

print("\n" + "═" * 70)
print("Example 6: Complete Validation Workflow\n")

def validate_fit(data, dist, alpha=0.05):
    """
    Complete validation of distribution fit.
    Returns dict with multiple test results.
    """
    results = {}
    
    # 1. AIC/BIC
    results['aic'] = dist.aic()
    results['bic'] = dist.bic()
    
    # 2. KS test
    ks_stat, ks_pval = stats.kstest(data, lambda x: dist.cdf(x))
    results['ks_pval'] = ks_pval
    results['ks_pass'] = ks_pval > alpha
    
    # 3. PIT uniformity
    pit = dist.cdf(data)
    pit_ks, pit_pval = stats.kstest(pit, 'uniform')
    results['pit_pval'] = pit_pval
    results['pit_pass'] = pit_pval > alpha
    
    # 4. Overall verdict
    results['all_pass'] = results['ks_pass'] and results['pit_pass']
    
    return results


# Test on good fit
data_good = np.random.lognormal(2, 0.5, 500)
dist_good = get_distribution('lognormal')
dist_good.fit(data_good)

val_good = validate_fit(data_good, dist_good)

print("Validation: Lognormal data → Lognormal fit\n")
print(f"  AIC:            {val_good['aic']:.2f}")
print(f"  BIC:            {val_good['bic']:.2f}")
print(f"  KS test:        {'PASS' if val_good['ks_pass'] else 'FAIL'} (p={val_good['ks_pval']:.3f})")
print(f"  PIT test:       {'PASS' if val_good['pit_pass'] else 'FAIL'} (p={val_good['pit_pval']:.3f})")
print(f"  Overall:        {'✓ GOOD FIT' if val_good['all_pass'] else '✗ POOR FIT'}\n")


# Test on poor fit
data_bimodal = np.concatenate([
    np.random.normal(10, 2, 250),
    np.random.normal(30, 3, 250)
])
dist_poor = get_distribution('normal')
dist_poor.fit(data_bimodal)

val_poor = validate_fit(data_bimodal, dist_poor)

print("Validation: Bimodal data → Normal fit (should fail)\n")
print(f"  AIC:            {val_poor['aic']:.2f}")
print(f"  BIC:            {val_poor['bic']:.2f}")
print(f"  KS test:        {'PASS' if val_poor['ks_pass'] else 'FAIL'} (p={val_poor['ks_pval']:.3f})")
print(f"  PIT test:       {'PASS' if val_poor['pit_pass'] else 'FAIL'} (p={val_poor['pit_pval']:.3f})")
print(f"  Overall:        {'✓ GOOD FIT' if val_poor['all_pass'] else '✗ POOR FIT (as expected)'}\n")


# ============================================================================
# KEY TAKEAWAYS
# ============================================================================

print("\n" + "═" * 70)
print("🎓 KEY TAKEAWAYS")
print("═" * 70)
print("""
1. MULTIPLE VALIDATION METHODS:
   - AIC/BIC: Relative comparison (lower better)
   - KS test: Formal hypothesis test (p > 0.05 = good)
   - Chi-square: For binned/discrete data
   - Q-Q plot: Visual assessment of quantiles
   - PIT: Probability integral transform uniformity

2. INTERPRETING P-VALUES:
   - p > 0.05: Cannot reject H₀ (good fit)
   - p < 0.05: Reject H₀ (poor fit)
   - But: Don't rely on single test!
   - With large n, even tiny deviations significant

3. RECOMMENDED WORKFLOW:
   a) Use AIC/BIC to select best candidate
   b) Validate winner with KS or chi-square test
   c) Visual check with Q-Q plot or histogram
   d) If critical application: bootstrap confidence intervals

4. WHEN FIT IS POOR:
   - Try different distribution family
   - Consider mixture models
   - Check for outliers/contamination
   - Transform data (log, sqrt, Box-Cox)
   - Accept that some data just doesn't fit standard distributions

5. NEXT STEPS:
   - See examples/02_advanced/03_bootstrap.py for uncertainty
   - See examples/03_plotting/ for diagnostic plots
   - See 06_verbose_mode.py for educational explanations
""")
