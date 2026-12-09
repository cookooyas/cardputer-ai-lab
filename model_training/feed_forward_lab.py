import argparse
import math

from character_tokenizer import CharacterTokenizer
from embedding import Embedding
from positional_encoding import PositionalEncoding
from multi_head_attention import MultiHeadAttention

from layer_normalization import (
    LayerNormalization,
    residual_add
)

from feed_forward import FeedForwardNetwork


def format_vector(vector):

    return "[" + ", ".join(
        f"{value:.6f}"
        for value in vector
    ) + "]"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--text", default="hello")
    parser.add_argument("--dim", type=int, default=8)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if not args.text or not args.text.isascii():
        parser.error("Invalid ASCII text")

    if args.dim <= 0 or args.dim % 2 != 0:
        parser.error("Invalid dimension")

    if args.heads <= 0 or args.dim % args.heads != 0:
        parser.error("Invalid head count")

    hidden_dim = (
        args.hidden
        if args.hidden is not None
        else args.dim * 4
    )

    if hidden_dim <= 0:
        parser.error("Invalid hidden dimension")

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

    inputs = encoder.forward(
        token_vectors
    )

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

    # 5. Residual + Layer Normalization
    normalization = LayerNormalization(
        args.dim
    )

    normalized_outputs = normalization.forward(
        residual_add(
            inputs,
            attention_outputs
        )
    )

    # 6. Feed Forward Network
    ffn = FeedForwardNetwork(
        args.dim,
        hidden_dim,
        seed=args.seed + 3
    )

    outputs = ffn.forward(
        normalized_outputs
    )

    # 7. 마지막 토큰의 중간 연산 확인
    hidden, last_output = ffn.forward_token(
        normalized_outputs[-1]
    )

    print("=== MODEL ===")

    print(f"Text: {args.text!r}")
    print(f"Tokens: {len(token_ids)}")
    print(f"Embedding Dim: {args.dim}")
    print(f"Heads: {args.heads}")
    print(f"Hidden Dim: {hidden_dim}")

    print("\n=== FFN STRUCTURE ===")

    print(
        f"W1 Shape: "
        f"{hidden_dim} x {args.dim}"
    )

    print(f"B1 Shape: {hidden_dim}")

    print(
        f"W2 Shape: "
        f"{args.dim} x {hidden_dim}"
    )

    print(f"B2 Shape: {args.dim}")

    print("\n=== LAST TOKEN PROCESS ===")

    print(f"Token: {args.text[-1]!r}")

    print(
        "Input: ",
        format_vector(normalized_outputs[-1])
    )

    print(
        "Hidden:",
        format_vector(hidden)
    )

    print(
        "Output:",
        format_vector(last_output)
    )

    # 8. ReLU 검증
    zero_count = sum(
        value == 0.0
        for value in hidden
    )

    negative_count = sum(
        value < 0.0
        for value in hidden
    )

    print("\n=== RELU CHECK ===")

    print(f"Hidden Units: {len(hidden)}")
    print(f"Zero Units: {zero_count}")
    print(f"Negative Units: {negative_count}")

    # 9. 토큰별 독립 연산 검증
    max_independent_error = 0.0

    for i, vector in enumerate(normalized_outputs):

        _, individual_output = ffn.forward_token(
            vector
        )

        error = max(
            abs(a - b)

            for a, b in zip(
                individual_output,
                outputs[i]
            )
        )

        max_independent_error = max(
            max_independent_error,
            error
        )

    # 10. Prefix Consistency 검증
    max_prefix_error = 0.0

    for length in range(1, len(inputs) + 1):

        prefix_inputs = inputs[:length]

        _, prefix_attention = attention.forward(
            prefix_inputs,
            causal=True
        )

        prefix_normalized = normalization.forward(
            residual_add(
                prefix_inputs,
                prefix_attention
            )
        )

        prefix_outputs = ffn.forward(
            prefix_normalized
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

    non_finite_count = sum(
        not math.isfinite(value)

        for vector in outputs

        for value in vector
    )

    # 11. 결과
    print("\n=== RESULT ===")

    print(
        f"Input Shape: "
        f"{len(inputs)} x {args.dim}"
    )

    print(
        f"Hidden Shape (Logical): "
        f"{len(inputs)} x {hidden_dim}"
    )

    print(
        f"Output Shape: "
        f"{len(outputs)} x {args.dim}"
    )

    print(
        f"FFN Parameters: "
        f"{ffn.parameter_count}"
    )

    print(
        f"FFN FP32 Weight Size: "
        f"{ffn.parameter_count * 4} B"
    )

    print(
        f"Hidden Per Token FP32 Size: "
        f"{hidden_dim * 4} B"
    )

    print(
        f"Max Independent Error: "
        f"{max_independent_error:.12e}"
    )

    print(
        f"Max Prefix Error: "
        f"{max_prefix_error:.12e}"
    )

    print(
        f"Non-Finite Values: "
        f"{non_finite_count}"
    )


if __name__ == "__main__":
    main()