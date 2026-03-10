

data = [5.9, 5.8, 5.2, 5.4, 6.1, 5.5]

x_min = min(data)
x_max = max(data)

print("=" * 55)
print("        PROGRAM 3: Min-Max Scalar")
print("=" * 55)
print(f"  Formula : x_scaled = (x - min) / (max - min)")
print(f"  Range   : [0, 1]")
print()
print(f"  Original Data : {data}")
print(f"  Min           : {x_min}")
print(f"  Max           : {x_max}")
print()

print(f"  {'Original (x)':>14} {'Formula':>28} {'Scaled':>8}")
print("  " + "-" * 53)

minmax_scaled = []
for x in data:
    scaled = round((x - x_min) / (x_max - x_min), 3)
    minmax_scaled.append(scaled)
    formula = f"({x} - {x_min}) / ({x_max} - {x_min})"
    print(f"  {x:>14} {formula:>28} {scaled:>8}")

print()
print(f"  Scaled Data : {minmax_scaled}")
print(f"  New Min     : {min(minmax_scaled)}  (always 0)")
print(f"  New Max     : {max(minmax_scaled)}  (always 1)")
print("=" * 55)