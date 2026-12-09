"""
Single Distribution Fitting
============================

Detailed guide to fitting a single distribution when you already
know which family to use (Normal, Gamma, Weibull, etc.).

Use Case:
---------
You have domain knowledge that your data follows a specific
distribution (e.g., Normal for measurements, Exponential for
waiting times) and want to estimate its parameters.

Author: Ali Sadeghi Aghili
"""

import numpy as np
from distfit_pro import get_distribution
from distfit_pro.core.config import config

print("═" * 70)
print("📊 SINGLE DISTRIBUTION FITTING")
print("═" * 70)


# ============================================================================
# EXAMPLE 1: Normal Distribution (Measurements)
# ============================================================================

print("\n" + "─" * 70)
print("Example 1: Normal Distribution - Product Weights\n")

# Manufacturing: widget weights (grams)
np.random.seed(42)
true_mean = 500.0
true_std = 5.0
weights = np.random.normal(true_mean, true_std, 200)

print(f"Sample: {len(weights)} widgets")
print(f"Measured mean: {weights.mean():.2f}g")
print(f"Measured std:  {weights.std():.2f}g\n")

# Fit Normal distribution
dist = get_distribution('normal')
dist.fit(weights)

print("Fitted Distribution:")
print(dist.summary())

# Practical questions
print("\n🔍 Quality Control Analysis:")
spec_lower = 490
spec_upper = 510

# Probability within spec
p_in_spec = dist.cdf(spec_upper) - dist.cdf(spec_lower)
print(f"• {p_in_spec*100:.2f}% of products within spec ({spec_lower}-{spec_upper}g)")

# Defect rate
p_underweight = dist.cdf(spec_lower)
p_overweight = 1 - dist.cdf(spec_upper)
print(f"• {p_underweight*100:.3f}% underweight (< {spec_lower}g)")
print(f"• {p_overweight*100:.3f}% overweight (> {spec_upper}g)")


# ============================================================================
# EXAMPLE 2: Exponential Distribution (Waiting Times)
# ============================================================================

print("\n" + "═" * 70)
print("Example 2: Exponential Distribution - Customer Arrivals\n")

# Call center: time between calls (minutes)
true_rate = 1/5  # Average 5 minutes between calls
inter_arrival_times = np.random.exponential(1/true_rate, 500)

print(f"Sample: {len(inter_arrival_times)} inter-arrival times")
print(f"Mean time between calls: {inter_arrival_times.mean():.2f} min\n")

# Fit Exponential
dist = get_distribution('exponential')
dist.fit(inter_arrival_times)

print("Fitted Distribution:")
print(dist.summary())

# Staffing questions
print("\n🔍 Staffing Analysis:")

# P(next call within 2 minutes)
p_within_2min = dist.cdf(2)
print(f"• {p_within_2min*100:.1f}% chance next call within 2 min")

# P(wait more than 10 minutes)
p_wait_10min = 1 - dist.cdf(10)
print(f"• {p_wait_10min*100:.1f}% chance of 10+ min quiet period")

# Expected calls per hour
expected_per_hour = 60 / dist.mean()
print(f"• Expected calls per hour: {expected_per_hour:.1f}")


# ============================================================================
# EXAMPLE 3: Gamma Distribution (Project Durations)
# ============================================================================

print("\n" + "═" * 70)
print("Example 3: Gamma Distribution - Task Completion Times\n")

# Software: task completion times (hours)
# Gamma is good for durations with a minimum (can't be instant)
task_times = np.random.gamma(shape=3, scale=2, size=300)

print(f"Sample: {len(task_times)} completed tasks")
print(f"Mean duration: {task_times.mean():.1f} hours")
print(f"Median duration: {np.median(task_times):.1f} hours\n")

# Fit Gamma
dist = get_distribution('gamma')
dist.fit(task_times)

print("Fitted Distribution:")
print(dist.summary())

# Planning questions
print("\n🔍 Sprint Planning:")

# P(task done in 4 hours)
p_done_4h = dist.cdf(4)
print(f"• {p_done_4h*100:.1f}% of tasks done within 4 hours")

# 90th percentile (for pessimistic estimates)
p90 = dist.ppf(0.90)
print(f"• 90th percentile duration: {p90:.1f} hours")
print(f"  (Use this for sprint planning buffer)")

# Expected duration for 10 tasks
expected_10_tasks = dist.mean() * 10
print(f"• Expected total for 10 tasks: {expected_10_tasks:.1f} hours")


# ============================================================================
# EXAMPLE 4: Weibull Distribution (Reliability)
# ============================================================================

print("\n" + "═" * 70)
print("Example 4: Weibull Distribution - Component Lifetimes\n")

# Engineering: LED bulb lifetimes (hours)
# Weibull models wear-out failures
lifetimes = np.random.weibull(a=2.5, size=150) * 10000

print(f"Sample: {len(lifetimes)} bulbs tested")
print(f"Mean lifetime: {lifetimes.mean():.0f} hours")
print(f"Median lifetime: {np.median(lifetimes):.0f} hours\n")

# Fit Weibull
dist = get_distribution('weibull')
dist.fit(lifetimes)

print("Fitted Distribution:")
print(dist.summary())

# Warranty analysis
print("\n🔍 Warranty Analysis:")

# P(failure before 5000 hours)
warranty_period = 5000
p_fail_warranty = dist.cdf(warranty_period)
print(f"• {p_fail_warranty*100:.2f}% fail before {warranty_period}h warranty")

# Median lifetime (50% survival)
median_life = dist.median()
print(f"• Median lifetime: {median_life:.0f} hours")

# MTTF (Mean Time To Failure)
mttf = dist.mean()
print(f"• MTTF: {mttf:.0f} hours")


# ============================================================================
# EXAMPLE 5: Method Comparison (MLE vs Method of Moments)
# ============================================================================

print("\n" + "═" * 70)
print("Example 5: Comparing Estimation Methods\n")

# Generate data
data = np.random.normal(100, 15, 500)

print("Fitting Normal distribution with two methods:\n")

# Method 1: MLE (default)
dist_mle = get_distribution('normal')
dist_mle.fit(data, method='mle')
print("MLE (Maximum Likelihood):")
print(f"  μ = {dist_mle.params['loc']:.3f}")
print(f"  σ = {dist_mle.params['scale']:.3f}")
print(f"  Log-Likelihood = {dist_mle.log_likelihood():.2f}")
print(f"  AIC = {dist_mle.aic():.2f}\n")

# Method 2: Method of Moments (faster)
dist_mom = get_distribution('normal')
dist_mom.fit(data, method='mom')
print("Method of Moments:")
print(f"  μ = {dist_mom.params['loc']:.3f}")
print(f"  σ = {dist_mom.params['scale']:.3f}")
print(f"  Log-Likelihood = {dist_mom.log_likelihood():.2f}")
print(f"  AIC = {dist_mom.aic():.2f}\n")

print("📝 Note: MLE usually more accurate, MOM faster.")
print("   For Normal distribution, they're almost identical!")


# ============================================================================
# EXAMPLE 6: Using Verbose Mode for Learning
# ============================================================================

print("\n" + "═" * 70)
print("Example 6: Verbose Mode (Educational)\n")

# Turn on verbose mode
config.set_verbosity('verbose')

print("Fitting with VERBOSE mode (explains each step):\n")

data = np.random.lognormal(2, 0.5, 200)
dist = get_distribution('lognormal')
dist.fit(data)  # Will show detailed explanations

# Turn off verbose
config.set_verbosity('normal')


# ============================================================================
# KEY TAKEAWAYS
# ============================================================================

print("\n" + "═" * 70)
print("🎓 KEY TAKEAWAYS")
print("═" * 70)
print("""
1. CHOOSE RIGHT DISTRIBUTION:
   - Normal: Symmetric measurements (heights, weights, errors)
   - Exponential: Memoryless waiting times (calls, failures)
   - Gamma: Task durations (has minimum time)
   - Weibull: Reliability (wear-out failures)
   - Lognormal: Right-skewed positive data (incomes, file sizes)

2. ACCESS METHODS:
   - dist.params: Get fitted parameters
   - dist.cdf(x): Cumulative probability
   - dist.ppf(q): Quantile function (inverse CDF)
   - dist.mean(), dist.median(), dist.std(): Moments
   - dist.summary(): Full statistical summary

3. ESTIMATION METHODS:
   - MLE (default): Most accurate, slower
   - Method of Moments: Faster, less accurate
   - Use MLE unless you have huge datasets

4. NEXT STEPS:
   - See 03_compare_distributions.py to test multiple families
   - See 05_goodness_of_fit.py for validation tests
   - See examples/02_advanced/ for advanced techniques
""")
