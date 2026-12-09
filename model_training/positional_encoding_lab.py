import argparse
import math

from character_tokenizer import CharacterTokenizer
from embedding import Embedding
from positional_encoding import PositionalEncoding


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

    parser.add_argument("--text", default="hello world")
    parser.add_argument("--dim", type=int, default=4)
    parser.add_argument("--offset", type=int, default=0)

    args = parser.parse_args()

    if not args.text or not args.text.isascii():
        parser.error("Invalid ASCII text")

    if args.dim <= 0 or args.dim % 2 != 0:
        parser.error("Dimension must be positive and even")

    if args.offset < 0:
        parser.error("Invalid offset")

    tokenizer = CharacterTokenizer(args.text)

    embedding = Embedding(
        tokenizer.vocab_size,
        args.dim,
        seed=42
    )

    position_encoder = PositionalEncoding(
        args.dim
    )

    token_ids = tokenizer.encode(args.text)

    # 기존 Embedding 조회
    token_vectors = [
        embedding.lookup(token_id)
        for token_id in token_ids
    ]

    # 위치 정보 추가
    encoded_vectors = position_encoder.forward(
        token_vectors,
        start_position=args.offset
    )

    print("=== MODEL ===")

    print(f"Text: {args.text!r}")
    print(f"Token IDs: {token_ids}")
    print(f"Embedding Dim: {args.dim}")
    print(f"Start Position: {args.offset}")

    print("\n=== POSITIONAL ENCODING ===")

    for i, char in enumerate(args.text):

        position = args.offset + i

        print(
            f"\nToken: {char!r} | "
            f"Position: {position}"
        )

        print(
            "Embedding:",
            format_vector(token_vectors[i])
        )

        print(
            "Position: ",
            format_vector(
                position_encoder.vector(position)
            )
        )

        print(
            "Combined: ",
            format_vector(encoded_vectors[i])
        )

    # 동일한 토큰이 다른 위치에 등장하는 경우 비교
    print("\n=== SAME TOKEN COMPARISON ===")

    previous = {}

    comparisons = 0

    for i, token_id in enumerate(token_ids):

        if token_id in previous:

            j = previous[token_id]

            before = distance(
                token_vectors[j],
                token_vectors[i]
            )

            after = distance(
                encoded_vectors[j],
                encoded_vectors[i]
            )

            print(
                f"Token: {args.text[i]!r} | "
                f"Positions: "
                f"{args.offset + j}, "
                f"{args.offset + i}"
            )

            print(
                f"Embedding Distance: {before:.6f}"
            )

            print(
                f"Encoded Distance:   {after:.6f}"
            )

            comparisons += 1

        previous[token_id] = i

    print("\n=== RESULT ===")

    print(f"Tokens: {len(token_ids)}")

    print(
        f"Output Shape: "
        f"{len(encoded_vectors)} x {args.dim}"
    )

    print(f"Repeated Token Comparisons: {comparisons}")

    print("Position Parameters: 0")


if __name__ == "__main__":
    main()