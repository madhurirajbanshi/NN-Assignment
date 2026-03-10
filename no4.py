

import math

data = [5.9, 5.8, 5.2, 5.4, 6.1, 5.5]

n         = len(data)
mean      = round(sum(data) / n, 4)
variance  = round(sum((x - mean) ** 2 for x in data) / n, 4)
std_dev   = round(math.sqrt(variance), 4)

print("=" * 55)
print("        PROGRAM 4: Standard Scalar")
print("=" * 55)
print(f"  Formula : x_scaled = (x - mean) / std_dev")
print(f"  Result  : Mean = 0, Std Dev = 1")
print()
print(f"  Original Data : {data}")
print(f"  N             : {n}")
print(f"  Mean (μ)      : {mean}")
print(f"  Variance (σ²) : {variance}")
print(f"  Std Dev  (σ)  : {std_dev}")
print()

print(f"  {'Original (x)':>14} {'Formula':>30} {'Scaled':>8}")
print("  " + "-" * 55)

standard_scaled = []
for x in data:
    scaled = round((x - mean) / std_dev, 3)
    standard_scaled.append(scaled)
    formula = f"({x} - {mean}) / {std_dev}"
    print(f"  {x:>14} {formula:>30} {scaled:>8}")

scaled_mean = round(sum(standard_scaled) / n, 3)
scaled_var  = round(sum((x - scaled_mean) ** 2 for x in standard_scaled) / n, 3)
scaled_std  = round(math.sqrt(scaled_var), 3)

print()
print(f"  Scaled Data : {standard_scaled}")
print(f"  New Mean    : {scaled_mean}   (always ~0)")
print(f"  New Std Dev : {scaled_std}    (always ~1)")