import argparse
import random

from self_attention import scaled_dot_product_attention
from multi_head_attention import MultiHeadAttention

from attention_gradients import (
    attention_backward,
    multi_head_backward
)

from transformer_gradients_lab import (
    check_gradients,
    print_result
)


def objective(outputs, gradients):

    return sum(
        a * b

        for row, gradient in zip(
            outputs,
            gradients
        )

        for a, b in zip(
            row,
            gradient
        )
    )


def parameter_pairs(layer, gradients):

    pairs = []

    for name in ("wq", "wk", "wv", "wo"):

        weights = (
            layer.wo
            if name == "wo"
            else getattr(layer.qkv, name)
        )

        pairs.extend(
            zip(weights, gradients[name])
        )

    return pairs


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--tokens", type=int, default=3)
    parser.add_argument("--dim", type=int, default=4)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.tokens <= 0 or args.dim <= 0:
        parser.error("Invalid dimension")

    if args.heads <= 0 or args.dim % args.heads != 0:
        parser.error("Invalid head count")

    rng = random.Random(args.seed)

    n = args.tokens
    d = args.dim

    def random_matrix():

        return [
            [
                rng.uniform(-1.0, 1.0)
                for _ in range(d)
            ]
            for _ in range(n)
        ]

    queries = random_matrix()
    keys = random_matrix()
    values = random_matrix()
    dy = random_matrix()

    results = []

    print("=== MODEL ===")

    print(f"Tokens: {n}")
    print(f"Dimension: {d}")
    print(f"Heads: {args.heads}")
    print(f"Head Dim: {d // args.heads}")
    print(f"Seed: {args.seed}")

    # 1. Self-Attention Gradient Check
    for causal in (True, False):

        _, weights, _ = (
            scaled_dot_product_attention(
                queries,
                keys,
                values,
                causal=causal
            )
        )

        dq, dk, dv = attention_backward(
            queries,
            keys,
            values,
            weights,
            dy,
            causal=causal
        )

        def attention_objective():

            _, _, outputs = (
                scaled_dot_product_attention(
                    queries,
                    keys,
                    values,
                    causal=causal
                )
            )

            return objective(outputs, dy)

        pairs = (
            list(zip(queries, dq))
            + list(zip(keys, dk))
            + list(zip(values, dv))
        )

        count, error = check_gradients(
            attention_objective,
            pairs
        )

        results.append(
            print_result(
                f"SELF ATTENTION (Causal={causal})",
                count,
                error
            )
        )

    # 2. Multi-Head Attention Gradient Check
    inputs = random_matrix()

    layer = MultiHeadAttention(
        d,
        args.heads,
        seed=args.seed + 1
    )

    for causal in (True, False):

        dx, gradients = multi_head_backward(
            layer,
            inputs,
            dy,
            causal=causal
        )

        def multi_head_objective():

            _, outputs = layer.forward(
                inputs,
                causal=causal
            )

            return objective(outputs, dy)

        pairs = (
            list(zip(inputs, dx))
            + parameter_pairs(layer, gradients)
        )

        count, error = check_gradients(
            multi_head_objective,
            pairs
        )

        results.append(
            print_result(
                f"MULTI HEAD ATTENTION (Causal={causal})",
                count,
                error
            )
        )

    # 3. 미래 토큰으로 기울기가 전달되는지 검증
    first_gradient = (
        [dy[0][:]]
        + [
            [0.0] * d
            for _ in range(n - 1)
        ]
    )

    dx, gradients = multi_head_backward(
        layer,
        inputs,
        first_gradient,
        causal=True
    )

    max_future_gradient = max(
        (
            abs(value)

            for row in dx[1:]

            for value in row
        ),
        default=0.0
    )

    max_qk_gradient = max(
        abs(value)

        for name in ("wq", "wk")

        for row in gradients[name]

        for value in row
    )

    print("\n=== CAUSAL GRADIENT CHECK ===")

    print(
        f"Max Future Input Gradient: "
        f"{max_future_gradient:.12e}"
    )

    print(
        f"Max QK Gradient: "
        f"{max_qk_gradient:.12e}"
    )

    # 4. 실제 가중치 갱신
    target = random_matrix()

    def mse_loss():

        _, outputs = layer.forward(
            inputs,
            causal=True
        )

        return sum(
            (a - b) ** 2

            for row, target_row in zip(
                outputs,
                target
            )

            for a, b in zip(
                row,
                target_row
            )
        ) / (n * d)

    before = mse_loss()

    _, outputs = layer.forward(
        inputs,
        causal=True
    )

    loss_gradients = [
        [
            2.0 * (a - b) / (n * d)

            for a, b in zip(
                row,
                target_row
            )
        ]

        for row, target_row in zip(
            outputs,
            target
        )
    ]

    _, gradients = multi_head_backward(
        layer,
        inputs,
        loss_gradients,
        causal=True
    )

    learning_rate = 0.01

    for weights, gradient in parameter_pairs(
        layer,
        gradients
    ):

        for i in range(len(weights)):

            weights[i] -= (
                learning_rate * gradient[i]
            )

    after = mse_loss()

    print("\n=== WEIGHT UPDATE ===")

    print(f"Learning Rate: {learning_rate}")
    print(f"Loss Before: {before:.12f}")
    print(f"Loss After:  {after:.12f}")
    print(f"Loss Change: {after - before:.12f}")

    # 5. 최종 결과
    causal_passed = (
        max_future_gradient < 1e-12
        and max_qk_gradient < 1e-12
    )

    print("\n=== RESULT ===")

    print(
        f"Gradient Checks Passed: "
        f"{sum(results)}/{len(results)}"
    )

    print(
        f"Causal Gradient Check: "
        f"{'PASS' if causal_passed else 'FAIL'}"
    )

    print(f"Loss Decreased: {after < before}")

    if not all(results) or not causal_passed:

        raise SystemExit(1)


if __name__ == "__main__":
    main()