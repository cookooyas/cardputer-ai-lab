import argparse
import math

from character_tokenizer import CharacterTokenizer
from embedding import Embedding
from positional_encoding import PositionalEncoding
from qkv_projection import QKVProjection


def format_vector(vector):

    return "[" + ", ".join(
        f"{value:.6f}"
        for value in vector
    ) + "]"


def distance(a, b):

    return math.sqrt(
        sum(
            (x - y) ** 2
            for x, y in zip(a, b)
        )
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--text", default="hello")
    parser.add_argument("--dim", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--no-position",
        action="store_true"
    )

    args = parser.parse_args()

    if not args.text or not args.text.isascii():
        parser.error("Invalid ASCII text")

    if args.dim <= 0 or args.dim % 2 != 0:
        parser.error("Dimension must be positive and even")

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

    print("=== MODEL ===")

    print(f"Text: {args.text!r}")
    print(f"Token IDs: {token_ids}")
    print(f"Tokens: {len(token_ids)}")
    print(f"Embedding Dim: {args.dim}")
    print(f"Position Enabled: {not args.no_position}")
    print(f"Seed: {args.seed}")

    print(
        f"QKV Parameters: "
        f"{projection.parameter_count}"
    )

    print(
        f"QKV FP32 Weight Size: "
        f"{projection.parameter_count * 4} B"
    )

    # 5. 토큰별 결과
    print("\n=== QKV PROJECTION ===")

    for i, char in enumerate(args.text):

        print(
            f"\nToken: {char!r} | "
            f"Position: {i}"
        )

        print(
            "Input:",
            format_vector(token_vectors[i])
        )

        print(
            "Query:",
            format_vector(queries[i])
        )

        print(
            "Key:  ",
            format_vector(keys[i])
        )

        print(
            "Value:",
            format_vector(values[i])
        )

    # 6. 동일 토큰 비교
    print("\n=== SAME TOKEN COMPARISON ===")

    previous = {}

    for i, token_id in enumerate(token_ids):

        if token_id in previous:

            j = previous[token_id]

            print(
                f"\nToken: {args.text[i]!r} | "
                f"Positions: {j}, {i}"
            )

            print(
                f"Query Distance: "
                f"{distance(queries[j], queries[i]):.6f}"
            )

            print(
                f"Key Distance:   "
                f"{distance(keys[j], keys[i]):.6f}"
            )

            print(
                f"Value Distance: "
                f"{distance(values[j], values[i]):.6f}"
            )

        previous[token_id] = i

    # 7. 전체 크기
    print("\n=== RESULT ===")

    print(
        f"Input Shape: "
        f"{len(token_vectors)} x {args.dim}"
    )

    print(f"Q Shape: {len(queries)} x {args.dim}")
    print(f"K Shape: {len(keys)} x {args.dim}")
    print(f"V Shape: {len(values)} x {args.dim}")

    workspace = (
        len(token_ids) * args.dim * 3 * 4
    )

    print(
        f"QKV Output FP32 Size: "
        f"{workspace} B"
    )


if __name__ == "__main__":
    main()