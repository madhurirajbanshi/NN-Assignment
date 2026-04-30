"""
Implement Backpropagation algorithm to train an ANN of configuration 3x2x2x1
to achieve majority function with 3-bit data.
Output of the network must be 1 when there are two or more 1’s in the data.
"""
import numpy as np

# Activation function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# Input dataset (3-bit)
X = np.array([
    [0,0,0],
    [0,0,1],
    [0,1,0],
    [0,1,1],
    [1,0,0],
    [1,0,1],
    [1,1,0],
    [1,1,1]
])

# function output
y = np.array([[0],[0],[0],[1],[0],[1],[1],[1]])

# Seed for reproducibility
np.random.seed(1)

# Weight initialization
# 3 -> 2 -> 2 -> 1
W1 = np.random.rand(3, 2)
b1 = np.random.rand(1, 2)

W2 = np.random.rand(2, 2)
b2 = np.random.rand(1, 2)

W3 = np.random.rand(2, 1)
b3 = np.random.rand(1, 1)

# Training parameters
lr = 0.5
epochs = 10000

# Training loop
for epoch in range(epochs):

    # Forward pass 
    z1 = np.dot(X, W1) + b1
    a1 = sigmoid(z1)

    z2 = np.dot(a1, W2) + b2
    a2 = sigmoid(z2)

    z3 = np.dot(a2, W3) + b3
    a3 = sigmoid(z3)

    #  Error 
    error = y - a3

    #  Backpropagation 
    d3 = error * sigmoid_derivative(a3)

    d2 = np.dot(d3, W3.T) * sigmoid_derivative(a2)

    d1 = np.dot(d2, W2.T) * sigmoid_derivative(a1)

    #  Update weights 
    W3 += np.dot(a2.T, d3) * lr
    b3 += np.sum(d3, axis=0, keepdims=True) * lr

    W2 += np.dot(a1.T, d2) * lr
    b2 += np.sum(d2, axis=0, keepdims=True) * lr

    W1 += np.dot(X.T, d1) * lr
    b1 += np.sum(d1, axis=0, keepdims=True) * lr


print("Final Output after training:")
print(np.round(a3))