# Perceptron Learning Algorithm with Min-Max Normalization
# Gender Classification: Male=+1, Female=-1
# Solution: α=1, Hard Limiter Activation

import math

# ─── Original Training Data ───────────────────────────────────────
raw_data = [
    ([5.9, 75],  1),   # Male
    ([5.8, 86],  1),   # Male
    ([5.2, 50], -1),   # Female
    ([5.4, 55], -1),   # Female
    ([6.1, 85],  1),   # Male
    ([5.5, 62], -1),   # Female
]

# ─── Step 1: Min-Max Normalization ────────────────────────────────
# Formula: y = (x - min) / (max - min)

heights = [x[0][0] for x in raw_data]
weights = [x[0][1] for x in raw_data]

h_min, h_max = min(heights), max(heights)
w_min, w_max = min(weights), max(weights)

print("=" * 70)
print("        PERCEPTRON LEARNING - Gender Classification")
print("=" * 70)
print("\nStep 1: Normalize inputs using Min-Max Scaling")
print(f"  Formula : y = (x - min) / (max - min)")
print(f"  Height  : min={h_min}, max={h_max}")
print(f"  Weight  : min={w_min}, max={w_max}")
print(f"\n  Example: Scaling 5.9 = (5.9-{h_min})/({h_max}-{h_min}) = "
      f"{5.9-h_min:.1f}/{h_max-h_min:.1f} = {(5.9-h_min)/(h_max-h_min):.3f}")

def minmax(val, vmin, vmax):
    return round((val - vmin) / (vmax - vmin), 3)

# Build normalized dataset
norm_data = []
for (h, w), t in raw_data:
    nh = minmax(h, h_min, h_max)
    nw = minmax(w, w_min, w_max)
    norm_data.append(([nh, nw], t))

# Print normalized table
print("\n" + "─" * 70)
print(f"  {'Original':^30}   {'Normalized':^30}")
print(f"  {'Height':>10} {'Weight':>8} {'Class':>8}   {'Height(x1)':>10} {'Weight(x2)':>10} {'Class(t)':>8}")
print("  " + "─" * 65)
for (h, w), t in raw_data:
    nh = minmax(h, h_min, h_max)
    nw = minmax(w, w_min, w_max)
    label = "Male" if t == 1 else "Female"
    print(f"  {h:>10} {w:>8} {label:>8}   {nh:>10.3f} {nw:>10.3f} {t:>8}")

# ─── Step 2: Perceptron Training ──────────────────────────────────
alpha = 1
w1, w2, bias = 0, 0, 0

def activation(net):
    if net > 0:   return  1
    elif net < 0: return -1
    else:         return  0

def fmt_upd(w_old, alpha, target, xi):
    result = round(w_old + alpha * target * xi, 3)
    return str(result), result

def fmt_bias(b_old, alpha, target):
    result = round(b_old + alpha * target, 3)
    return str(result), result

print("\n" + "=" * 70)
print(f"  Solution:  α={alpha}")
print("=" * 70)

epoch = 0
max_epochs = 100

while True:
    epoch += 1
    print(f"\nEpoch #{epoch}")
    print(f"{'Input':<18} {'w1(old)':>8} {'w2(old)':>8} {'b(old)':>7} {'v':>7} {'y':>4} {'w1(new)':>9} {'w2(new)':>9} {'b(new)':>8}")
    print("-" * 85)

    no_error = True

    for (x1, x2), target in norm_data:
        w1_old, w2_old, b_old = w1, w2, bias
        net = round(w1_old * x1 + w2_old * x2 + b_old, 3)
        y   = activation(net)
        error = target - y

        inp_str = f"{x1},{x2},{target}"

        if error != 0:
            no_error = False
            w1_str, w1   = fmt_upd(w1_old, alpha, target, x1)
            w2_str, w2   = fmt_upd(w2_old, alpha, target, x2)
            b_str,  bias = fmt_bias(b_old, alpha, target)
        else:
            w1_str = str(round(w1, 3))
            w2_str = str(round(w2, 3))
            b_str  = str(round(bias, 3))

        print(f"{inp_str:<18} {w1_old:>8} {w2_old:>8} {b_old:>7} {net:>7} {y:>4} {w1_str:>9} {w2_str:>9} {b_str:>8}")

    print()
    print("  φ(x) = { 1  if x > 0")
    print("         {-1  if x < 0    [Hard Limiter Activation]")
    print("         { 0  if x = 0")

    if no_error:
        print(f"\n  ✅ Converged after {epoch} epoch(s)!")
        break
    if epoch >= max_epochs:
        print(f"\n  ⚠️  Max epochs ({max_epochs}) reached.")
        break

# ─── Final Weights ────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  FINAL LEARNED PARAMETERS")
print("=" * 70)
print(f"  w1 (Height) = {round(w1, 3)}")
print(f"  w2 (Weight) = {round(w2, 3)}")
print(f"  Bias        = {round(bias, 3)}")

# ─── Verification ─────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  VERIFICATION ON TRAINING DATA")
print("=" * 70)
print(f"  {'Input (norm)':<18} {'Net':>8} {'Output':>8} {'Expected':>10} {'Match':>6}")
print("  " + "-" * 55)
for (x1, x2), target in norm_data:
    net = round(w1 * x1 + w2 * x2 + bias, 4)
    out = activation(net)
    exp = "Male" if target == 1 else "Female"
    lbl = "Male" if out == 1 else "Female"
    match = "✅" if out == target else "❌"
    print(f"  ({x1},{x2}){'':4} {net:>8} {out:>8} {exp:>10} {match:>6}")

# ─── Predict New Inputs ───────────────────────────────────────────
print("\n" + "=" * 70)
print("  PREDICTION FOR NEW INPUTS")
print("=" * 70)
test = [[6, 82], [5.3, 52]]
print(f"  {'Original':>12} {'Normalized':>16} {'Net':>8} {'Output':>8} {'Class':>10}")
print("  " + "-" * 60)
for (h, wt) in test:
    nh = minmax(h,  h_min, h_max)
    nw = minmax(wt, w_min, w_max)
    net = round(w1 * nh + w2 * nw + bias, 4)
    out = activation(net)
    lbl = "Male" if out == 1 else "Female"
    print(f"  ({h},{wt}){'':6} ({nh:.3f},{nw:.3f}){'':4} {net:>8} {out:>8} {lbl:>10}  ✅")
