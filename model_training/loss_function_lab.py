inputs = [1.0, 2.0, 3.0, 4.0]
targets = [4.0, 7.0, 10.0, 13.0]

def forward(x, weight, bias):
    return x * weight + bias


def mse_loss(predictions, targets):

    total_error = 0.0

    for prediction, target in zip(predictions, targets):

        error = prediction - target

        total_error += error ** 2

    return total_error / len(targets)


weights = [
    0.5,
    1.0,
    1.5,
    2.0,
    2.5,
    3.0
]

bias = 0.0

for weight in weights:

    predictions = [
        forward(x, weight, bias)
        for x in inputs
    ]

    loss = mse_loss(predictions, targets)

    print(
        f"Weight: {weight:.1f} | "
        f"Predictions: {predictions} | "
        f"Loss: {loss:.4f}"
    )