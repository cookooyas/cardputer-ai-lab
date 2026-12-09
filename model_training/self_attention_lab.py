import argparse

from character_tokenizer import CharacterTokenizer
from embedding import Embedding
from positional_encoding import PositionalEncoding
from qkv_projection import QKVProjection
from self_attention import scaled_dot_product_attention


def format_vector(vector):

    return "[" + ", ".join(
        f"{value:.6f}"
        for value in vector
    ) + "]"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--text", default="hello")
    parser.add_argument("--dim", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--query", type=int, default=None)

    parser.add_argument(
        "--no-position",
        action="store_true"
    )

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
    if not args.no_position:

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

    # 5. Self-Attention
    scores, weights, outputs = (
        scaled_dot_product_attention(
            queries,
            keys,
            values
        )
    )

    count = len(token_ids)

    query_index = (
        args.query
        if args.query is not None
        else count - 1
    )

    if not 0 <= query_index < count:
        parser.error("Invalid query index")

    print("=== MODEL ===")

    print(f"Text: {args.text!r}")
    print(f"Tokens: {count}")
    print(f"Embedding Dim: {args.dim}")
    print(f"Position Enabled: {not args.no_position}")

    # 6. 전체 Attention Matrix
    print("\n=== ATTENTION MATRIX (%) ===")

    print(
        "       "
        + " ".join(
            f"{i:7d}"
            for i in range(count)
        )
    )

    for i, row in enumerate(weights):

        percentages = " ".join(
            f"{value * 100:7.2f}"
            for value in row
        )

        print(
            f"{i:2d} {args.text[i]!r:4s} "
            f"{percentages}"
        )

    # 7. 특정 토큰의 Attention 분석
    print("\n=== SELECTED QUERY ===")

    print(
        f"Token: {args.text[query_index]!r}"
    )

    print(f"Position: {query_index}")

    print("\nPosition | Token | Score | Weight")

    for i in range(count):

        print(
            f"{i:8d} | "
            f"{args.text[i]!r:5s} | "
            f"{scores[query_index][i]:9.6f} | "
            f"{weights[query_index][i] * 100:7.3f}%"
        )

    # 8. Attention 적용 전후 비교
    print("\n=== CONTEXTUAL OUTPUT ===")

    print(
        "Input: ",
        format_vector(token_vectors[query_index])
    )

    print(
        "Value: ",
        format_vector(values[query_index])
    )

    print(
        "Output:",
        format_vector(outputs[query_index])
    )

    # 9. 확률 합계 검증
    max_sum_error = max(
        abs(sum(row) - 1.0)
        for row in weights
    )

    print("\n=== RESULT ===")

    print(f"Score Shape: {count} x {count}")

    print(
        f"Attention Shape: {count} x {count}"
    )

    print(
        f"Output Shape: {count} x {args.dim}"
    )

    print(
        f"Max Weight Sum Error: "
        f"{max_sum_error:.12e}"
    )

    print(
        f"Score FP32 Size: "
        f"{count * count * 4} B"
    )

    print(
        f"Attention FP32 Size: "
        f"{count * count * 4} B"
    )

    print(
        f"Output FP32 Size: "
        f"{count * args.dim * 4} B"
    )


if __name__ == "__main__":
    main()