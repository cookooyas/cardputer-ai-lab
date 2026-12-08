# 학습 데이터
inputs = [1.0, 2.0, 3.0, 4.0]
targets = [2.0, 4.0, 6.0, 8.0]


# 초기 파라미터
weight = 0.5
bias = 0.0

learning_rate = 0.05
epochs = 10


# 1. 순전파
def forward(x, weight, bias):
    return x * weight + bias


# 2. 손실 함수
def mse_loss(predictions, targets):

    total_error = 0.0

    for prediction, target in zip(predictions, targets):

        error = prediction - target

        total_error += error ** 2

    return total_error / len(targets)


# 3. Gradient 계산
def calculate_gradient(inputs, predictions, targets):

    gradient = 0.0

    for x, prediction, target in zip(
        inputs, predictions, targets
    ):

        error = prediction - target

        gradient += 2 * error * x

    return gradient / len(targets)


# 4. 모델 학습
for epoch in range(epochs):

    predictions = [
        forward(x, weight, bias)
        for x in inputs
    ]

    loss = mse_loss(predictions, targets)

    gradient = calculate_gradient(
        inputs,
        predictions,
        targets
    )

    print(
        f"Epoch: {epoch + 1:02d} | "
        f"Weight: {weight:.8f} | "
        f"Loss: {loss:.8f} | "
        f"Gradient: {gradient:.8f}"
    )

    # 경사하강법
    weight -= learning_rate * gradient


# 5. 학습 완료 후 검증
print("\n=== TRAINING COMPLETE ===")

print(f"Final Weight: {weight:.8f}")
print(f"Final Bias: {bias:.8f}")

predictions = [
    forward(x, weight, bias)
    for x in inputs
]

print("Final Loss:", mse_loss(predictions, targets))


# 6. 학습에 없었던 입력값으로 추론
print("\n=== INFERENCE ===")

for x in [5.0, 10.0, 100.0]:

    prediction = forward(x, weight, bias)

    print(f"Input: {x} -> Output: {prediction:.6f}")