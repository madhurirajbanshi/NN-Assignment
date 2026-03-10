
training_data = [
    ([-1, -1], -1),
    ([-1,  1], -1),
    ([ 1, -1], -1),
    ([ 1,  1],  1),
]

# Initialize weights and bias to 0
w = [0, 0]
bias = 0
learning_rate = 1
threshold = 0.5  # activation threshold

def activation(net):
    """Bipolar step activation function"""
    if net > threshold:
        return 1
    elif net < -threshold:
        return -1
    else:
        return 0  # no update zone (net == 0)

def predict(x, w, bias):
    net = bias + sum(wi * xi for wi, xi in zip(w, x))
    return activation(net), net

print(f"\nInitial Weights : w1={w[0]}, w2={w[1]}")
print(f"Initial Bias    : b={bias}")
print(f"Learning Rate   : α={learning_rate}")
print(f"Threshold       : θ={threshold}")

epoch = 0
max_epochs = 100

while True:
    epoch += 1
    print(f" EPOCH {epoch}")
    print(f"{'x1':>4} {'x2':>4} {'Target':>7} {'Net':>6} {'Output':>7} {'Error':>6} | {'w1':>6} {'w2':>6} {'bias':>6}")

    no_error = True

    for x, target in training_data:
        output, net = predict(x, w, bias)
        error = target - output

        if error != 0:
            no_error = False
            # Update weights and bias
            w[0] += learning_rate * error * x[0]
            w[1] += learning_rate * error * x[1]
            bias  += learning_rate * error

        print(f"{x[0]:>4} {x[1]:>4} {target:>7} {net:>6.1f} {output:>7} {error:>6} | {w[0]:>6} {w[1]:>6} {bias:>6}")

    if no_error:
        print(f"\n✅ Converged after {epoch} epoch(s)! No errors in this epoch.")
        break

    if epoch >= max_epochs:
        print(f"\n⚠️  Reached max epochs ({max_epochs}) without full convergence.")
        break

print(" FINAL LEARNED PARAMETERS")
print(f"  Weight w1 : {w[0]}")
print(f"  Weight w2 : {w[1]}")
print(f"  Bias      : {bias}")

print(f"\n{'x1':>4} {'x2':>4} {'Net Input':>10} {'Output':>8} {'Expected':>10} {'Match':>6}")

all_correct = True
for x, target in training_data:
    out, net = predict(x, w, bias)
    match = "✅" if out == target else "❌"
    if out != target:
        all_correct = False
    print(f"{x[0]:>4} {x[1]:>4} {net:>10.1f} {out:>8} {target:>10} {match:>6}")

print("\n" + ("✅ All outputs correct! AND Gate learned successfully." 
              if all_correct else "❌ Some outputs incorrect."))

