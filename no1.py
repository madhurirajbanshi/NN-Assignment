
# Step 1: Get inputs
input_number = int(input("Enter Number of Inputs: "))
inputs = []
for i in range(input_number):
    inputs.append(float(input(f"Enter Value of input {i+1}: ")))
print("Inputs are:", inputs)

# Step 2: Get weights (automatically same number as inputs)
weights = []
for i in range(input_number):
    weights.append(float(input(f"Enter Value of weight {i+1}: ")))
print("Weights are:", weights)

u = [inputs[i] * weights[i] for i in range(input_number)]
print("Weighted inputs are:", u)
weighted_sum = sum(u)
print("Sum of weighted inputs:", weighted_sum)

bias = float(input("Enter value of bias: "))
weighted_sum_bias = weighted_sum + bias
print("Weighted sum with bias:", weighted_sum_bias)

c = float(input("Enter value of Threshold: "))

if weighted_sum_bias >= c:
    o = 1
    print("Neuron is FIRED ")
else:
    o = 0
    print("Neuron is NOT fired ")

print(f"Weighted sum: {weighted_sum_bias}, Threshold: {c}, Output: {o}")