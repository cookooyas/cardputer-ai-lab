import argparse

from character_tokenizer import CharacterTokenizer
from embedding import Embedding
from positional_encoding import PositionalEncoding
from qkv_projection import QKVProjection
from self_attention import scaled_dot_product_attention


def print_matrix(title, text, weights):

    print(f"\n=== {title} ===")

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


def max_difference(a, b):

    return max(
        abs(x - y)
        for x, y in zip(a, b)
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--text", default="hello")
    parser.add_argument("--dim", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if not args.text or not args.text.isascii():
        parser.error("Invalid ASCII text")

    if args.dim <= 0 or args.dim % 2 != 0:
        parser.error("Invalid dimension")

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

    # 4. QKV Projection
    projection = QKVProjection(
        args.dim,
        seed=args.seed + 1
    )

    queries, keys, values = projection.forward(
        token_vectors
    )

    # 5. 일반 Attention
    _, normal_weights, normal_outputs = (
        scaled_dot_product_attention(
            queries,
            keys,
            values,
            causal=False
        )
    )

    # 6. Causal Attention
    _, causal_weights, causal_outputs = (
        scaled_dot_product_attention(
            queries,
            keys,
            values,
            causal=True
        )
    )

    count = len(token_ids)

    print("=== MODEL ===")

    print(f"Text: {args.text!r}")
    print(f"Tokens: {count}")
    print(f"Embedding Dim: {args.dim}")

    # 7. Mask 적용 전후 비교
    print_matrix(
        "NORMAL ATTENTION (%)",
        args.text,
        normal_weights
    )

    print_matrix(
        "CAUSAL ATTENTION (%)",
        args.text,
        causal_weights
    )

    # 8. 미래 토큰 참조 비율 검증
    normal_future_weight = sum(
        normal_weights[0][1:]
    )

    max_future_weight = max(
        (
            causal_weights[i][j]

            for i in range(count)

            for j in range(i + 1, count)
        ),
        default=0.0
    )

    print("\n=== FUTURE TOKEN CHECK ===")

    print(
        f"Normal First Query Future Weight: "
        f"{normal_future_weight * 100:.6f}%"
    )

    print(
        f"Causal Max Future Weight: "
        f"{max_future_weight:.12e}"
    )

    # 9. 확률 합계 검사
    max_sum_error = max(
        abs(sum(row) - 1.0)
        for row in causal_weights
    )

    # 마지막 토큰은 모든 토큰 참조 가능
    last_output_error = max_difference(
        normal_outputs[-1],
        causal_outputs[-1]
    )

    # 10. 문장 일부만 입력했을 때와 비교
    print("\n=== PREFIX CONSISTENCY ===")

    max_prefix_error = 0.0

    for length in range(1, count + 1):

        _, _, prefix_outputs = (
            scaled_dot_product_attention(
                queries[:length],
                keys[:length],
                values[:length],
                causal=True
            )
        )

        error = max_difference(
            prefix_outputs[-1],
            causal_outputs[length - 1]
        )

        max_prefix_error = max(
            max_prefix_error,
            error
        )

        print(
            f"Prefix: {args.text[:length]!r} | "
            f"Error: {error:.12e}"
        )

    print("\n=== RESULT ===")

    print(
        f"Max Future Weight: "
        f"{max_future_weight:.12e}"
    )

    print(
        f"Max Weight Sum Error: "
        f"{max_sum_error:.12e}"
    )

    print(
        f"Last Output Error: "
        f"{last_output_error:.12e}"
    )

    print(
        f"Max Prefix Error: "
        f"{max_prefix_error:.12e}"
    )

    allowed = count * (count + 1) // 2

    print(
        f"Allowed Connections: {allowed}"
    )

    print(
        f"Blocked Connections: "
        f"{count * count - allowed}"
    )


if __name__ == "__main__":
    main()