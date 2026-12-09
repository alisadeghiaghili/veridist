"""
Verbose Mode & Educational Features
====================================

Learn about distributions while fitting! Verbose mode provides
plain-language explanations of every step.

Use Case:
---------
You're learning statistics, teaching, or want to understand
what's happening under the hood.

Author: Ali Sadeghi Aghili
"""

import numpy as np
from distfit_pro import get_distribution, DistributionFitter
from distfit_pro.core.config import config

print("═" * 70)
print("📚 VERBOSE MODE & EDUCATIONAL FEATURES")
print("═" * 70)


# ============================================================================
# EXAMPLE 1: Basic Verbose Fitting
# ============================================================================

print("\n" + "─" * 70)
print("Example 1: Fitting with Explanations\n")

# Enable verbose mode
config.set_verbosity('verbose')

print("🔊 VERBOSE MODE ENABLED")
print("Watch as distfit-pro explains each step...\n")
print("═" * 70)
print()

# Generate data
data = np.random.normal(100, 15, 500)

# Fit with verbose mode
dist = get_distribution('normal')
dist.fit(data)  # Will show detailed explanations

print()
print("═" * 70)
print("✓ Fitting complete!\n")

# Turn off verbose for cleaner output in next examples
config.set_verbosity('normal')


# ============================================================================
# EXAMPLE 2: Learning About Distributions
# ============================================================================

print("\n" + "═" * 70)
print("Example 2: Distribution Explanations\n")

# Get educational info about distributions
dists = ['normal', 'exponential', 'gamma', 'weibull', 'lognormal']

for name in dists:
    dist = get_distribution(name)
    print(f"\n📖 {dist.info.display_name}:")
    print(f"   {dist.explain()}")
    print(f"   Parameters: {', '.join(dist.info.parameters)}")
    print(f"   Support: {dist.info.support}")


# ============================================================================
# EXAMPLE 3: Verbose Comparison
# ============================================================================

print("\n" + "═" * 70)
print("Example 3: Comparing Distributions (Verbose)\n")

config.set_verbosity('verbose')

print("Generating right-skewed data (like income)...\n")
income_data = np.random.lognormal(10, 1, 300)

print("\nTrying multiple distributions:\n")
print("═" * 70)
print()

fitter = DistributionFitter(income_data)
results = fitter.fit(distributions=['normal', 'lognormal', 'gamma'])  # Explains comparison process

print()
print("═" * 70)
print("\nComparison complete!\n")

config.set_verbosity('normal')


# ============================================================================
# EXAMPLE 4: Understanding Parameters
# ============================================================================

print("\n" + "═" * 70)
print("Example 4: Parameter Interpretations\n")

def explain_parameters(dist):
    """Print user-friendly parameter explanations"""
    print(f"\n{dist.info.display_name} Distribution:\n")
    
    if dist.info.name == 'normal':
        print(f"  μ (mu/loc):    {dist.params['loc']:.3f}")
        print(f"                 → Center of the bell curve")
        print(f"                 → Average value")
        print(f"\n  σ (sigma/scale): {dist.params['scale']:.3f}")
        print(f"                 → Width of the bell curve")
        print(f"                 → Typical deviation from mean")
        print(f"                 → 68% of data within μ±σ")
        
    elif dist.info.name == 'exponential':
        rate = 1 / dist.params['scale']
        print(f"  λ (lambda/rate): {rate:.3f}")
        print(f"                   → Event rate between events")
        
    elif dist.info.name == 'gamma':
        print(f"  α (alpha/shape): {dist.params['alpha']:.3f}")
        print(f"                   → Number of exponential stages")
        print(f"  β (beta/scale):  {dist.params['scale']:.3f}")
        print(f"                   → Scale of each stage")
        print(f"  Mean:            {dist.mean():.3f}")
        print(f"                   → α × β")
        
    elif dist.info.name == 'weibull':
        print(f"  c (shape):       {dist.params['alpha']:.3f}")
        if dist.params['alpha'] < 1:
            print(f"                   → Decreasing failure rate")
        elif dist.params['alpha'] > 1:
            print(f"                   → Increasing failure rate (wear-out)")
        else:
            print(f"                   → Constant failure rate (exponential)")
        print(f"  Scale:           {dist.params['scale']:.3f}")
        print(f"                   → Characteristic lifetime")


# Examples
print("\n1. Normal Distribution (symmetric):")
data1 = np.random.normal(50, 10, 300)
dist1 = get_distribution('normal')
dist1.fit(data1)
explain_parameters(dist1)

print("\n2. Exponential Distribution (memoryless):")
data2 = np.random.exponential(5, 300)
dist2 = get_distribution('exponential')
dist2.fit(data2)
explain_parameters(dist2)

print("\n3. Gamma Distribution (task durations):")
data3 = np.random.gamma(3, 2, 300)
dist3 = get_distribution('gamma')
dist3.fit(data3)
explain_parameters(dist3)


# ============================================================================
# EXAMPLE 5: Interactive Learning
# ============================================================================

print("\n" + "═" * 70)
print("Example 5: Learning Through Examples\n")

def demonstrate_distribution(name, data_generator, description):
    """Show distribution with context"""
    print(f"\n{'='*70}")
    print(f"📘 {name.upper()}")
    print(f"{'='*70}")
    print(f"\n{description}\n")
    
    # Generate and fit
    data = data_generator()
    dist = get_distribution(name)
    dist.fit(data)
    
    print("Fitted Parameters:")
    for param, value in dist.params.items():
        print(f"  {param}: {value:.3f}")
    
    print(f"\nKey Statistics:")
    print(f"  Mean:     {dist.mean():.3f}")
    print(f"  Median:   {dist.median():.3f}")
    print(f"  Std Dev:  {dist.std():.3f}")
    
    try:
        print(f"  Skewness: {dist.skewness():.3f}")
    except Exception:
        pass
    
    print(f"\nTypical Questions:")
    
    if name == 'normal':
        p90 = dist.ppf(0.90)
        print(f"  • Top 10% threshold: {p90:.2f}")
        print(f"  • P(X > {dist.mean():.1f}): 50% (symmetric!)")
        
    elif name == 'exponential':
        p_half = dist.cdf(dist.mean())
        print(f"  • P(wait < mean): {p_half*100:.1f}% (always 63.2%!)")
        print(f"  • Median wait: {dist.median():.2f} (< mean due to skew)")
        
    elif name == 'weibull':
        print(f"  • Median lifetime: {dist.median():.2f}")
        print(f"  • 10% failure by: {dist.ppf(0.10):.2f}")


# Demonstrations
demonstrate_distribution(
    'normal',
    lambda: np.random.normal(70, 10, 500),
    """Use Case: Test scores, measurement errors, biological traits
Shape: Symmetric bell curve
Key Property: Mean = Median = Mode"""
)

demonstrate_distribution(
    'exponential',
    lambda: np.random.exponential(10, 500),
    """Use Case: Time between events (calls, failures, arrivals)
Shape: Decreasing exponential
Key Property: Memoryless - past doesn't affect future"""
)

demonstrate_distribution(
    'weibull',
    lambda: np.random.weibull(2.5, 500) * 1000,
    """Use Case: Product lifetimes, reliability engineering
Shape: Can model infant mortality, random failure, or wear-out
Key Property: Shape parameter determines failure pattern"""
)


# ============================================================================
# EXAMPLE 6: Verbosity Levels
# ============================================================================

print("\n" + "═" * 70)
print("Example 6: Different Verbosity Levels\n")

data = np.random.gamma(2, 3, 300)
dist = get_distribution('gamma')

print("Testing different verbosity levels:\n")

levels = ['silent', 'normal', 'verbose']

for level in levels:
    print(f"\n{'─'*70}")
    print(f"Level: {level.upper()}\n")
    
    config.set_verbosity(level)
    
    if level == 'silent':
        print("(No output except errors)")
    
    dist_test = get_distribution('gamma')
    dist_test.fit(data)
    
    if level != 'verbose':
        print(f"✓ Fitting completed ({level} mode)")

config.set_verbosity('normal')


# ============================================================================
# KEY TAKEAWAYS
# ============================================================================

print("\n" + "═" * 70)
print("🎓 KEY TAKEAWAYS")
print("═" * 70)
print("""
1. VERBOSITY LEVELS:
   - 'silent':  No output (only errors)
   - 'normal':  Standard output (default)
   - 'verbose': Detailed explanations of each step

2. ENABLE VERBOSE MODE:
   from distfit_pro.core.config import config
   config.set_verbosity('verbose')

3. LEARNING FEATURES:
   - dist.explain(): What the distribution represents
   - dist.info: Metadata (parameters, support, etc.)
   - Verbose mode explains:
     * Data characteristics
     * Why certain methods chosen
     * Parameter meanings
     * Statistical interpretations

4. BEST FOR:
   - Learning statistics
   - Teaching / tutoring
   - Debugging fit issues
   - Understanding model selection
   - Building intuition

5. MULTILINGUAL SUPPORT:
   - Set language: config.set_language('fa') for Persian
   - Supports: en, fa, de
   - See examples/04_multilingual/ for details

6. NEXT STEPS:
   - Practice with real datasets
   - Try examples/02_advanced/ for complex scenarios
   - See documentation for full API reference
   - Contribute translations or examples!
""")

print("\n" + "═" * 70)
print("✅ BASIC EXAMPLES COMPLETE!\n")
print("Next: Explore examples/02_advanced/ for:")
print("  • Weighted fitting (survey data)")
print("  • Censored data (reliability)")
print("  • Bootstrap confidence intervals")
print("  • Mixture models")
print("  • Custom optimization")
print("═" * 70)
