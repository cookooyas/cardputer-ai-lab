import argparse

from character_tokenizer import CharacterTokenizer
from embedding import Embedding
from positional_encoding import PositionalEncoding
from multi_head_attention import MultiHeadAttention


def format_vector(vector):

    return "[" + ", ".join(
        f"{value:.6f}"
        for value in vector
    ) + "]"


def print_matrix(text, weights):

    print(
        "       "
        + " ".join(
            f"{i:7d}"
            for i in range(len(text))
        )
    )

    for i, row in enumerate(weights):

        percentages = " ".join(
            f"{value * 100:7.2f}"
            for value in row
        )

        print(
            f"{i:2d} {text[i]!r:4s} "
            f"{percentages}"
        )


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

    token_vectors = encoder.forward(
        token_vectors
    )

    # 4. Multi-Head Attention
    attention = MultiHeadAttention(
        args.dim,
        args.heads,
        seed=args.seed + 1
    )

    head_weights, outputs = attention.forward(
        token_vectors,
        causal=True
    )

    count = len(token_ids)

    print("=== MODEL ===")

    print(f"Text: {args.text!r}")
    print(f"Tokens: {count}")
    print(f"Embedding Dim: {args.dim}")
    print(f"Heads: {args.heads}")
    print(f"Head Dim: {attention.head_dim}")

    print(f"Parameters: {attention.parameter_count}")

    print(
        f"FP32 Weight Size: "
        f"{attention.parameter_count * 4} B"
    )

    # 5. Head별 Attention Matrix
    for head, weights in enumerate(head_weights):

        print(f"\n=== HEAD {head + 1} ATTENTION (%) ===")

        print_matrix(
            args.text,
            weights
        )

    # 6. 마지막 토큰의 Attention 비교
    print("\n=== LAST TOKEN ATTENTION ===")

    print(f"Query: {args.text[-1]!r}")

    for i, char in enumerate(args.text):

        percentages = " | ".join(
            f"H{head + 1}: "
            f"{head_weights[head][-1][i] * 100:.3f}%"

            for head in range(args.heads)
        )

        print(
            f"Position: {i:2d} | "
            f"Token: {char!r:4s} | "
            f"{percentages}"
        )

    # 7. Head 간 Attention 차이
    max_head_difference = max(
        (
            abs(
                head_weights[a][i][j]
                - head_weights[b][i][j]
            )

            for a in range(args.heads)

            for b in range(a + 1, args.heads)

            for i in range(count)

            for j in range(count)
        ),
        default=0.0
    )

    # 8. 미래 토큰 차단 검증
    max_future_weight = max(
        (
            weights[i][j]

            for weights in head_weights

            for i in range(count)

            for j in range(i + 1, count)
        ),
        default=0.0
    )

    # 9. 확률 합계 검증
    max_sum_error = max(
        abs(sum(row) - 1.0)

        for weights in head_weights

        for row in weights
    )

    # 10. Prefix Consistency 검증
    max_prefix_error = 0.0

    for length in range(1, count + 1):

        _, prefix_outputs = attention.forward(
            token_vectors[:length],
            causal=True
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

    print("\n=== OUTPUT ===")

    print(
        "Last Token Input: ",
        format_vector(token_vectors[-1])
    )

    print(
        "Last Token Output:",
        format_vector(outputs[-1])
    )

    print("\n=== RESULT ===")

    print(
        f"Attention Shape: "
        f"{args.heads} x {count} x {count}"
    )

    print(
        f"Output Shape: "
        f"{count} x {args.dim}"
    )

    print(
        f"Max Head Difference: "
        f"{max_head_difference:.12e}"
    )

    print(
        f"Max Future Weight: "
        f"{max_future_weight:.12e}"
    )

    print(
        f"Max Weight Sum Error: "
        f"{max_sum_error:.12e}"
    )

    print(
        f"Max Prefix Error: "
        f"{max_prefix_error:.12e}"
    )

    print(
        f"Attention FP32 Size: "
        f"{args.heads * count * count * 4} B"
    )

    print(
        f"Output FP32 Size: "
        f"{count * args.dim * 4} B"
    )


if __name__ == "__main__":
    main()