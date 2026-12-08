# 학습 데이터
inputs = [1.0, 2.0, 3.0, 4.0]
targets = [2.0, 4.0, 6.0, 8.0]


# 초기 가중치
w1 = 0.5
w2 = 1.0
w3 = 0.5
w4 = 0.5

learning_rate = 0.01
epochs = 50


# 활성화 함수
def relu(x):
    return max(0.0, x)


# 활성화 함수의 미분
def relu_derivative(x):
    return 1.0 if x > 0 else 0.0


# 순전파
def forward(x, w1, w2, w3, w4):

    z1 = x * w1
    z2 = x * w2

    h1 = relu(z1)
    h2 = relu(z2)

    prediction = h1 * w3 + h2 * w4

    return z1, z2, h1, h2, prediction


# 모델 학습
for epoch in range(1, epochs + 1):

    total_loss = 0.0

    dw1 = 0.0
    dw2 = 0.0
    dw3 = 0.0
    dw4 = 0.0

    for x, target in zip(inputs, targets):

        # 1. Forward
        z1, z2, h1, h2, prediction = forward(
            x, w1, w2, w3, w4
        )

        # 2. Loss
        error = prediction - target

        total_loss += error ** 2

        # 3. 출력값에 대한 Gradient
        dy = 2 * error

        # 4. 출력층 역전파
        dw3 += dy * h1
        dw4 += dy * h2

        # 5. 은닉층 역전파
        dh1 = dy * w3
        dh2 = dy * w4

        dz1 = dh1 * relu_derivative(z1)
        dz2 = dh2 * relu_derivative(z2)

        dw1 += dz1 * x
        dw2 += dz2 * x

    # 6. Gradient 및 Loss의 평균
    n = len(inputs)

    dw1 /= n
    dw2 /= n
    dw3 /= n
    dw4 /= n

    loss = total_loss / n

    if epoch == 1 or epoch % 10 == 0:

        print(
            f"Epoch: {epoch:02d} | "
            f"Loss: {loss:.10f} | "
            f"W: [{w1:.8f}, {w2:.8f}, "
            f"{w3:.8f}, {w4:.8f}]"
        )

    # 7. 모든 가중치 갱신
    w1 -= learning_rate * dw1
    w2 -= learning_rate * dw2
    w3 -= learning_rate * dw3
    w4 -= learning_rate * dw4


# 학습 완료
print("\n=== TRAINING COMPLETE ===")

print(f"W1: {w1:.8f}")
print(f"W2: {w2:.8f}")
print(f"W3: {w3:.8f}")
print(f"W4: {w4:.8f}")


# 최종 Loss 검증
total_loss = 0.0

for x, target in zip(inputs, targets):

    *_, prediction = forward(
        x, w1, w2, w3, w4
    )

    total_loss += (prediction - target) ** 2

print(f"Final Loss: {total_loss / len(inputs)}")


# 새로운 입력값 추론
print("\n=== INFERENCE ===")

for x in [5.0, 10.0, 100.0]:

    *_, prediction = forward(
        x, w1, w2, w3, w4
    )

    print(
        f"Input: {x} -> "
        f"Output: {prediction:.6f}"
    )