import argparse

from character_tokenizer import CharacterTokenizer
from embedding import Embedding
from positional_encoding import PositionalEncoding
from multi_head_attention import MultiHeadAttention

from layer_normalization import (
    LayerNormalization,
    residual_add
)


def format_vector(vector):

    return "[" + ", ".join(
        f"{value:.6f}"
        for value in vector
    ) + "]"


def statistics(vector):

    mean = sum(vector) / len(vector)

    variance = sum(
        (value - mean) ** 2
        for value in vector
    ) / len(vector)

    return mean, variance


def print_statistics(name, vector):

    mean, variance = statistics(vector)

    print(f"\n{name}")

    print("Vector:  ", format_vector(vector))
    print(f"Mean:     {mean:.6f}")
    print(f"Variance: {variance:.6f}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--text", default="hello")
    parser.add_argument("--dim", type=int, default=8)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if not args.text or not args.text.isascii():
        parser.error("Invalid ASCII text")

    if args.dim <= 0 or args.dim % 2 != 0:
        parser.error("Invalid dimension")

    if args.heads <= 0 or args.dim % args.heads != 0:
        parser.error("Invalid head count")

    # 1. Tokenizer
    tokenizer = CharacterTokenizer(args.text)

    token_ids = tokenizer.encode(args.text)

    # 2. Embedding
    embedding = Embedding(
        tokenizer.vocab_size,
        args.dim,
        args.seed
    )

    token_vectors = [
        embedding.lookup(token_id)
        for token_id in token_ids
    ]

    # 3. Positional Encoding
    encoder = PositionalEncoding(args.dim)

    inputs = encoder.forward(token_vectors)

    # 4. Multi-Head Attention
    attention = MultiHeadAttention(
        args.dim,
        args.heads,
        seed=args.seed + 1
    )

    _, attention_outputs = attention.forward(
        inputs,
        causal=True
    )

    # 5. Residual Connection
    residual_outputs = residual_add(
        inputs,
        attention_outputs
    )

    # 6. Layer Normalization
    normalization = LayerNormalization(
        args.dim
    )

    outputs = normalization.forward(
        residual_outputs
    )

    print("=== MODEL ===")

    print(f"Text: {args.text!r}")
    print(f"Tokens: {len(token_ids)}")
    print(f"Embedding Dim: {args.dim}")
    print(f"Heads: {args.heads}")

    print(
        f"Attention Parameters: "
        f"{attention.parameter_count}"
    )

    print(
        f"Normalization Parameters: "
        f"{normalization.parameter_count}"
    )

    # 7. 마지막 토큰의 연산 과정
    print("\n=== LAST TOKEN PROCESS ===")

    print(f"Token: {args.text[-1]!r}")

    print_statistics(
        "INPUT",
        inputs[-1]
    )

    print_statistics(
        "ATTENTION OUTPUT",
        attention_outputs[-1]
    )

    print_statistics(
        "RESIDUAL OUTPUT",
        residual_outputs[-1]
    )

    print_statistics(
        "NORMALIZED OUTPUT",
        outputs[-1]
    )

    # 8. 전체 토큰의 정규화 결과 검증
    print("\n=== NORMALIZATION CHECK ===")

    max_mean_error = 0.0
    max_variance_error = 0.0

    for i, vector in enumerate(outputs):

        mean, variance = statistics(vector)

        max_mean_error = max(
            max_mean_error,
            abs(mean)
        )

        max_variance_error = max(
            max_variance_error,
            abs(variance - 1.0)
        )

        print(
            f"Token: {args.text[i]!r:4s} | "
            f"Position: {i:2d} | "
            f"Mean: {mean:10.6f} | "
            f"Variance: {variance:.6f}"
        )

    # 9. 모든 값이 동일한 벡터 검사
    constant_vector = [100.0] * args.dim

    constant_output = normalization.normalize(
        constant_vector
    )

    print("\n=== CONSTANT VECTOR CHECK ===")

    print(
        "Input: ",
        format_vector(constant_vector)
    )

    print(
        "Output:",
        format_vector(constant_output)
    )

    # 10. Attention + Residual + Normalization
    # 전체 Prefix Consistency 검사
    max_prefix_error = 0.0

    for length in range(1, len(inputs) + 1):

        prefix_inputs = inputs[:length]

        _, prefix_attention = attention.forward(
            prefix_inputs,
            causal=True
        )

        prefix_residual = residual_add(
            prefix_inputs,
            prefix_attention
        )

        prefix_outputs = normalization.forward(
            prefix_residual
        )

        error = max(
            abs(a - b)

            for a, b in zip(
                prefix_outputs[-1],
                outputs[length - 1]
            )
        )

        max_prefix_error = max(
            max_prefix_error,
            error
        )

    # 11. 결과
    total_parameters = (
        attention.parameter_count
        + normalization.parameter_count
    )

    print("\n=== RESULT ===")

    print(
        f"Output Shape: "
        f"{len(outputs)} x {args.dim}"
    )

    print(
        f"Max Mean Error: "
        f"{max_mean_error:.12e}"
    )

    print(
        f"Max Variance Error: "
        f"{max_variance_error:.12e}"
    )

    print(
        f"Max Prefix Error: "
        f"{max_prefix_error:.12e}"
    )

    print(
        f"Total Parameters: "
        f"{total_parameters}"
    )

    print(
        f"Total FP32 Weight Size: "
        f"{total_parameters * 4} B"
    )


if __name__ == "__main__":
    main()