import struct
import math
from pathlib import Path


# 학습 데이터
inputs = [1.0, 2.0, 3.0, 4.0]
targets = [2.0, 4.0, 6.0, 8.0]


# 활성화 함수
def relu(x):
    return max(0.0, x)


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


# 1. 모델 학습
def train():

    w1 = 0.5
    w2 = 1.0
    w3 = 0.5
    w4 = 0.5

    learning_rate = 0.01
    epochs = 50

    for epoch in range(1, epochs + 1):

        total_loss = 0.0

        dw1 = 0.0
        dw2 = 0.0
        dw3 = 0.0
        dw4 = 0.0

        for x, target in zip(inputs, targets):

            z1, z2, h1, h2, prediction = forward(
                x, w1, w2, w3, w4
            )

            error = prediction - target

            total_loss += error ** 2

            dy = 2 * error

            # 출력층 역전파
            dw3 += dy * h1
            dw4 += dy * h2

            # 은닉층 역전파
            dh1 = dy * w3
            dh2 = dy * w4

            dz1 = dh1 * relu_derivative(z1)
            dz2 = dh2 * relu_derivative(z2)

            dw1 += dz1 * x
            dw2 += dz2 * x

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

        w1 -= learning_rate * dw1
        w2 -= learning_rate * dw2
        w3 -= learning_rate * dw3
        w4 -= learning_rate * dw4

    return w1, w2, w3, w4


# 2. 모델 파일 저장
def export_model(weights, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    binary = struct.pack("<4f", *weights)

    path.write_bytes(binary)

    print("\n=== MODEL EXPORT ===")
    print(f"Path: {path}")
    print(f"Format: FP32 Little Endian")
    print(f"Parameters: {len(weights)}")
    print(f"File Size: {path.stat().st_size} B")
    print(f"Binary: {binary.hex(' ')}")


# 3. 모델 파일 로딩
def load_model(path):

    binary = path.read_bytes()

    expected_size = struct.calcsize("<4f")

    if len(binary) != expected_size:
        raise ValueError("Invalid model size")

    weights = struct.unpack("<4f", binary)

    return weights


# 4. Export 결과 검증
def verify_model(original, loaded):

    print("\n=== PARAMETER VERIFICATION ===")

    for i, (before, after) in enumerate(
        zip(original, loaded),
        start=1
    ):

        error = abs(before - after)

        print(
            f"W{i}: "
            f"{before:.12f} -> "
            f"{after:.12f} | "
            f"Error: {error:.12f}"
        )

    print("\n=== EXPORTED MODEL INFERENCE ===")

    passed = True

    for x in [1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 100.0]:

        *_, prediction = forward(x, *loaded)

        expected = x * 2.0

        valid = math.isclose(
            prediction,
            expected,
            rel_tol=1e-6,
            abs_tol=1e-6
        )

        print(
            f"Input: {x:6.1f} | "
            f"Output: {prediction:.8f} | "
            f"Expected: {expected:.1f} | "
            f"{'PASS' if valid else 'FAIL'}"
        )

        passed = passed and valid

    print(f"\nTest: {'PASS' if passed else 'FAIL'}")

    return passed


# 메인 실행
def main():

    # 모델 학습
    weights = train()

    print("\n=== TRAINING COMPLETE ===")

    for i, weight in enumerate(weights, start=1):
        print(f"W{i}: {weight:.12f}")

    # 모델 파일 경로
    model_path = (
        Path(__file__).resolve().parent.parent
        / "model_artifacts"
        / "trained_dense_model.bin"
    )

    # 모델 저장
    export_model(weights, model_path)

    # 저장된 모델 재로딩
    loaded_weights = load_model(model_path)

    # 추론 검증
    passed = verify_model(
        weights,
        loaded_weights
    )

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()