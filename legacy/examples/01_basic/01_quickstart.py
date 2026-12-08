"""
Quickstart Example
==================

The fastest way to get started with distfit-pro.
Fit a distribution to your data in 3 lines of code!

Use Case:
---------
You have measurement data and want to know which probability
distribution fits it best - quickly!

Author: Ali Sadeghi Aghili
"""

import numpy as np
from distfit_pro import DistributionFitter

print("═" * 70)
print("⚡ QUICKSTART: Fit Distribution in 3 Lines")
print("═" * 70)

# ============================================================================
# EXAMPLE 1: Absolute Minimum Code
# ============================================================================

print("\n📊 Example 1: Minimal Code (3 lines)\n")

# Generate some data (e.g., customer wait times in minutes)
wait_times = np.random.gamma(2, 2, 1000)

print(f"Generated {len(wait_times)} wait time observations")
print(f"Range: {wait_times.min():.1f} - {wait_times.max():.1f} minutes")
print(f"Mean: {wait_times.mean():.1f} minutes\n")

# 3-line solution
fitter = DistributionFitter(wait_times)
results = fitter.fit()
print(results.summary())


# ============================================================================
# EXAMPLE 2: With Common Options
# ============================================================================

print("\n" + "═" * 70)
print("📊 Example 2: Most Common Usage Pattern\n")

# Sales data (e.g., daily revenue in thousands)
revenue = np.random.lognormal(3, 0.5, 500)

print(f"Analyzing {len(revenue)} days of revenue data")
print(f"Total revenue: ${revenue.sum()/1000:.1f}M")
print(f"Median daily: ${np.median(revenue):.1f}K\n")

# Fit with specific distributions (faster than trying all)
fitter = DistributionFitter(revenue)
results = fitter.fit(distributions=['normal', 'lognormal', 'gamma'])

print("\n🏆 Best Distribution:")
print(results.summary())

# Get the winner
best = results.best_model
print(f"\n✓ Best fit: {best.info.display_name}")
print(f"✓ Parameters: {best.params}")


# ============================================================================
# EXAMPLE 3: Quick Predictions
# ============================================================================

print("\n" + "═" * 70)
print("📊 Example 3: Make Predictions Immediately\n")

# Exam scores (0-100)
scores = np.random.normal(75, 10, 200)
scores = np.clip(scores, 0, 100)  # Keep in valid range

print(f"Class size: {len(scores)} students")
print(f"Average score: {scores.mean():.1f}")
print(f"Std deviation: {scores.std():.1f}\n")

# Fit and predict
fitter = DistributionFitter(scores)
results = fitter.fit()
best = results.best_model

# Answer: What % of students scored above 85?
prob_above_85 = 1 - best.cdf(85)
print(f"📈 Probability of score > 85: {prob_above_85*100:.1f}%")

# Answer: What score is needed to be in top 10%?
top_10_threshold = best.ppf(0.90)
print(f"🎯 Top 10% threshold: {top_10_threshold:.1f} points")

# Answer: Expected score range for middle 50%
q25 = best.ppf(0.25)
q75 = best.ppf(0.75)
print(f"📊 Middle 50% score range: {q25:.1f} - {q75:.1f}")


# ============================================================================
# EXAMPLE 4: Visualize Results (if matplotlib available)
# ============================================================================

try:
    import matplotlib.pyplot as plt
    
    print("\n" + "═" * 70)
    print("📊 Example 4: Quick Visualization\n")
    
    # Response times (milliseconds)
    response_times = np.random.exponential(50, 800)
    
    fitter = DistributionFitter(response_times)
    results = fitter.fit()
    
    # Plot
    fig = results.plot(show_top_n=3)
    fig.suptitle('API Response Time Distribution', fontsize=14, fontweight='bold')
    fig.tight_layout()
    print("✓ Plot created! (showing top 3 distributions)")
    print("  Close the plot window to continue...")
    plt.show()
    
except ImportError:
    print("\n⚠️  matplotlib not installed - skipping visualization")
    print("   Install with: pip install matplotlib")


# ============================================================================
# KEY TAKEAWAYS
# ============================================================================

print("\n" + "═" * 70)
print("🎓 KEY TAKEAWAYS")
print("═" * 70)
print("""
1. THREE STEPS to fit distributions:
   - Create fitter: fitter = DistributionFitter(data)
   - Fit data:      results = fitter.fit()
   - Get results:   results.summary() or results.best_model

2. OPTIONAL but useful:
   - Specify distributions=['normal', 'gamma'] for speed
   - Use .plot() for quick visualization
   - Access best.cdf(), best.ppf() for predictions

3. NEXT STEPS:
   - See 02_single_distribution.py for detailed single dist fitting
   - See 03_compare_distributions.py for systematic comparison
   - See examples/02_advanced/ for weighted fitting, bootstrapping, etc.
""")
