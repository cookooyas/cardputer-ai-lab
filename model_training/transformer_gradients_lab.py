import argparse
import math
import random

from feed_forward import FeedForwardNetwork
from layer_normalization import LayerNormalization

from transformer_gradients import (
    dense_backward,
    layer_norm_backward,
    ffn_backward
)


def dot(a, b):

    return sum(
        x * y
        for x, y in zip(a, b)
    )


def check_gradients(
    objective,
    pairs,
    epsilon=1e-5
):

    max_error = 0.0
    count = 0

    for vector, gradients in pairs:

        for i, expected in enumerate(gradients):

            original = vector[i]

            try:

                # 가중치 증가
                vector[i] = original + epsilon
                plus = objective()

                # 가중치 감소
                vector[i] = original - epsilon
                minus = objective()

            finally:

                # 원래 값 복구
                vector[i] = original

            numerical = (
                plus - minus
            ) / (2.0 * epsilon)

            if (
                not math.isfinite(numerical)
                or not math.isfinite(expected)
            ):
                raise RuntimeError(
                    "Non-finite gradient"
                )

            error = abs(
                numerical - expected
            )

            max_error = max(
                max_error,
                error
            )

            count += 1

    return count, max_error


def ffn_parameter_pairs(ffn, gradients):

    return (
        [
            (ffn.b1, gradients["b1"]),
            (ffn.b2, gradients["b2"])
        ]

        + list(
            zip(ffn.w1, gradients["w1"])
        )

        + list(
            zip(ffn.w2, gradients["w2"])
        )
    )


def print_result(name, count, error):

    print(f"\n=== {name} ===")

    print(f"Checked Values: {count}")
    print(f"Max Gradient Error: {error:.12e}")

    passed = error < 1e-6

    print(
        f"Test: {'PASS' if passed else 'FAIL'}"
    )

    return passed


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--dim", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.dim <= 0 or args.hidden <= 0:
        parser.error("Invalid dimension")

    rng = random.Random(args.seed)

    def random_vector(size):

        return [
            rng.uniform(-1.0, 1.0)
            for _ in range(size)
        ]

    x = random_vector(args.dim)
    dy = random_vector(args.dim)

    print("=== MODEL ===")

    print(f"Dimension: {args.dim}")
    print(f"Hidden Dimension: {args.hidden}")
    print(f"Seed: {args.seed}")

    results = []

    # 1. Dense Layer Gradient Check
    weights = [
        random_vector(args.dim)
        for _ in range(args.dim)
    ]

    biases = random_vector(args.dim)

    dx, dw, db = dense_backward(
        x,
        weights,
        dy
    )

    def dense_objective():

        output = FeedForwardNetwork.dense(
            x,
            weights,
            biases
        )

        return dot(output, dy)

    pairs = (
        [(x, dx), (biases, db)]
        + list(zip(weights, dw))
    )

    count, error = check_gradients(
        dense_objective,
        pairs
    )

    results.append(
        print_result("DENSE BACKWARD", count, error)
    )

    # 2. Layer Normalization Gradient Check
    layer = LayerNormalization(args.dim)

    # 초기값이 아닌 Gamma, Beta에서도 검증
    layer.gamma = random_vector(args.dim)
    layer.beta = random_vector(args.dim)

    dx, dgamma, dbeta = layer_norm_backward(
        layer,
        x,
        dy
    )

    def norm_objective():

        return dot(
            layer.normalize(x),
            dy
        )

    count, error = check_gradients(
        norm_objective,
        [
            (x, dx),
            (layer.gamma, dgamma),
            (layer.beta, dbeta)
        ]
    )

    results.append(
        print_result(
            "LAYER NORM BACKWARD",
            count,
            error
        )
    )

    # 3. FFN Gradient Check
    ffn = FeedForwardNetwork(
        args.dim,
        args.hidden,
        seed=args.seed + 1
    )

    dx, gradients = ffn_backward(
        ffn,
        x,
        dy
    )

    def ffn_objective():

        _, output = ffn.forward_token(x)

        return dot(output, dy)

    pairs = (
        [(x, dx)]
        + ffn_parameter_pairs(ffn, gradients)
    )

    count, error = check_gradients(
        ffn_objective,
        pairs
    )

    results.append(
        print_result("FFN BACKWARD", count, error)
    )

    # 4. 실제 가중치 갱신 실험
    target = random_vector(args.dim)

    def mse_loss():

        _, output = ffn.forward_token(x)

        return sum(
            (a - b) ** 2

            for a, b in zip(output, target)

        ) / args.dim

    before = mse_loss()

    _, output = ffn.forward_token(x)

    loss_gradients = [
        2.0 * (a - b) / args.dim

        for a, b in zip(output, target)
    ]

    _, gradients = ffn_backward(
        ffn,
        x,
        loss_gradients
    )

    learning_rate = 0.01

    # Gradient Descent
    for vector, gradient in ffn_parameter_pairs(
        ffn,
        gradients
    ):

        for i in range(len(vector)):

            vector[i] -= (
                learning_rate * gradient[i]
            )

    after = mse_loss()

    print("\n=== WEIGHT UPDATE ===")

    print(f"Learning Rate: {learning_rate}")
    print(f"Loss Before: {before:.12f}")
    print(f"Loss After:  {after:.12f}")
    print(f"Loss Change: {after - before:.12f}")

    print("\n=== RESULT ===")

    print(
        f"Gradient Checks Passed: "
        f"{sum(results)}/{len(results)}"
    )

    print(f"Loss Decreased: {after < before}")

    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()