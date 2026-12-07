def dense_forward(x, weights, biases, apply_relu):

    output = []

    for w, b in zip(weights, biases):

        z = sum(xi * wi for xi, wi in zip(x, w)) + b

        if apply_relu:
            z = max(0.0, z)

        output.append(z)

    return output


# Input
x = [2.0, 3.0, 4.0]


# Layer 1 Parameters
w1 = [
    [0.5, 0.25, -1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 1.0],
    [-1.0, 1.0, 0.0]
]

b1 = [1.25, 0.0, -1.0, 0.0]


# Layer 2 Parameters
w2 = [
    [1.0, 0.5, -0.5, 1.0],
    [-1.0, 1.0, 0.5, -2.0]
]

b2 = [0.5, -1.0]


# Forward Propagation
h = dense_forward(x, w1, b1, True)

y = dense_forward(h, w2, b2, False)


# Validation
passed = (
    h == [0.0, 2.0, 6.0, 1.0]
    and y == [-0.5, 2.0]
)

print("NETWORK LAB")
print("Input:", x)
print("Hidden:", h)
print("Output:", y)
print("Test:", "PASS" if passed else "FAIL")