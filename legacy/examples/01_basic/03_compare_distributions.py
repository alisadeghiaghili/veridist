"""
Comparing Multiple Distributions
=================================

Systematic approach to finding the best distribution
for your data by comparing multiple candidates.

Use Case:
---------
You don't know which distribution fits your data best.
Compare multiple families and select winner using AIC/BIC.

Author: Ali Sadeghi Aghili
"""

import numpy as np
from distfit_pro import DistributionFitter, compare_distributions

print("═" * 70)
print("📊 COMPARING MULTIPLE DISTRIBUTIONS")
print("═" * 70)


# ============================================================================
# EXAMPLE 1: Basic Comparison with DistributionFitter
# ============================================================================

print("\n" + "─" * 70)
print("Example 1: Automatic Distribution Selection\n")

# E-commerce: daily sales amounts ($)
np.random.seed(123)
sales = np.random.lognormal(mean=7, sigma=0.8, size=365)

print(f"Data: {len(sales)} days of sales")
print(f"Mean: ${sales.mean():.2f}")
print(f"Median: ${np.median(sales):.2f}")
print(f"Std: ${sales.std():.2f}\n")

# Compare common distributions
fitter = DistributionFitter(sales)
results = fitter.fit(distributions=[
    'normal',
    'lognormal', 
    'gamma',
    'exponential',
    'weibull'
])

print("Comparison Results:")
print(results.summary())

print("\n🏆 Winner:")
best = results.best_model
print(f"  {best.info.display_name}")
print(f"  Parameters: {best.params}")
print(f"  AIC: {best.aic():.2f}")


# ============================================================================
# EXAMPLE 2: Detailed Comparison with Ranking
# ============================================================================

print("\n" + "═" * 70)
print("Example 2: Ranked Comparison with Statistics\n")

# Manufacturing: defect rates per batch
defect_rates = np.random.beta(a=2, b=20, size=200) * 100  # percentage

print(f"\nData: {len(defect_rates)} batches")
print(f"Mean defect rate: {defect_rates.mean():.2f}%")
print(f"Range: {defect_rates.min():.2f}% - {defect_rates.max():.2f}%\n")

# Compare distributions
candidates = ['normal', 'gamma', 'beta', 'weibull', 'lognormal']
comparison = compare_distributions(defect_rates, candidates)

print("📊 Ranking (by AIC):\n")
print(comparison.to_table())

best_name = comparison.get_best()['distribution']
print(f"\n✓ Best fit: {best_name}")


# ============================================================================
# EXAMPLE 3: Using Different Metrics
# ============================================================================

print("\n" + "═" * 70)
print("Example 3: Comparison Using BIC (Bayesian IC)\n")

# Server response times (ms)
response_times = np.random.gamma(shape=2, scale=50, size=1000)

print(f"\nData: {len(response_times)} API calls")
print(f"Mean response: {response_times.mean():.1f}ms")
print(f"95th percentile: {np.percentile(response_times, 95):.1f}ms\n")

# BIC penalizes complexity more than AIC
# Good for larger datasets
fitter = DistributionFitter(response_times)
results = fitter.fit(
    distributions=['normal', 'gamma', 'exponential', 'weibull'],
    criterion='bic'  # Use BIC instead of AIC
)

print("Results (ranked by BIC):")
print(results.summary())


# ============================================================================
# EXAMPLE 4: Family-Specific Comparison
# ============================================================================

print("\n" + "═" * 70)
print("Example 4: Comparing Within Distribution Family\n")

# Financial returns (symmetric, possibly heavy-tailed)
returns = np.random.standard_t(df=5, size=500) * 0.02  # 2% volatility

print(f"\nData: {len(returns)} daily returns")
print(f"Mean: {returns.mean()*100:.3f}%")
print(f"Std: {returns.std()*100:.2f}%\n")

# Compare symmetric distributions
# (Normal vs t-distribution for heavy tails)
fitter = DistributionFitter(returns)
results = fitter.fit(distributions=['normal', 'studentt', 'laplace'])

print("Comparison of Symmetric Distributions:")
print(results.summary())

best = results.best_model
print(f"\n💡 Insight: {best.info.display_name} captures tail behavior better")


# ============================================================================
# EXAMPLE 5: Visual Comparison
# ============================================================================

try:
    import matplotlib.pyplot as plt
    
    print("\n" + "═" * 70)
    print("Example 5: Visual Comparison of Top Candidates\n")
    
    # Website load times (ms)
    load_times = np.random.lognormal(mean=5, sigma=0.6, size=800)
    
    print(f"Data: {len(load_times)} page loads")
    print(f"Median: {np.median(load_times):.0f}ms\n")
    
    # Fit and plot top 3
    fitter = DistributionFitter(load_times)
    results = fitter.fit()
    
    fig = results.plot(show_top_n=3)
    fig.suptitle('Website Load Time Distribution Comparison', 
                 fontsize=14, fontweight='bold')
    fig.tight_layout()
    
    print("✓ Created comparison plot (top 3 distributions)")
    print("  Close window to continue...")
    plt.show()
    
except ImportError:
    print("\n⚠️  matplotlib not available - skipping visualization")


# ============================================================================
# EXAMPLE 6: Practical Decision Making
# ============================================================================

print("\n" + "═" * 70)
print("Example 6: Using Comparison for Real Decisions\n")

# Customer lifetime value (CLV)
clv_data = np.random.pareto(a=2.5, size=500) * 1000 + 500

print(f"\nData: {len(clv_data)} customers")
print(f"Mean CLV: ${clv_data.mean():.2f}")
print(f"Median CLV: ${np.median(clv_data):.2f}\n")

# Compare candidates
fitter = DistributionFitter(clv_data)
results = fitter.fit(distributions=[
    'normal',
    'lognormal',
    'gamma',
    'pareto'  # Good for power-law data
])
print(results.summary())

best = results.best_model

# Use best distribution for business planning
print("\n💼 Business Insights:")

# Top 10% customers
top_10_threshold = best.ppf(0.90)
print(f"• Top 10% customer threshold: ${top_10_threshold:.2f}")

# Expected revenue from 1000 new customers
expected_total = best.mean() * 1000
print(f"• Expected total from 1000 customers: ${expected_total:,.2f}")

# 95% confidence interval for single customer
ci_low = best.ppf(0.025)
ci_high = best.ppf(0.975)
print(f"• 95% CI for single customer: ${ci_low:.2f} - ${ci_high:.2f}")


# ============================================================================
# KEY TAKEAWAYS
# ============================================================================

print("\n" + "═" * 70)
print("🎓 KEY TAKEAWAYS")
print("═" * 70)
print("""
1. TWO WAYS TO COMPARE:
   a) DistributionFitter class (automatic, user-friendly)
      - fitter = DistributionFitter(data)
      - results = fitter.fit(distributions=[...])
      - results.summary() shows ranking
   
   b) compare_distributions() function (programmatic)
      - comparison = compare_distributions(data, candidates)
      - comparison.to_table() shows the ranking
      - comparison.get_best() returns the winner

2. SELECTION METRICS:
   - AIC (Akaike): General purpose, balances fit vs complexity
   - BIC (Bayesian): Penalizes complexity more (prefer for large data)
   - Log-Likelihood: Raw fit quality (ignore complexity)
   - Use AIC by default, BIC for n > 1000

3. CANDIDATE SELECTION:
   - Start with domain knowledge (physics, business logic)
   - Common starting sets:
     * Positive data: [lognormal, gamma, weibull, exponential]
     * Symmetric: [normal, studentt, laplace]
     * Bounded: [beta, uniform]
     * Counts: [poisson, negative_binomial]

4. INTERPRETATION:
   - Small ΔAIC < 2: Models essentially equivalent
   - ΔAIC 2-10: Winner clearly better
   - ΔAIC > 10: Winner much better

5. NEXT STEPS:
   - See 05_goodness_of_fit.py for validation tests
   - See examples/03_plotting/ for beautiful comparisons
   - See examples/02_advanced/01_weighted_fitting.py for survey data
""")
