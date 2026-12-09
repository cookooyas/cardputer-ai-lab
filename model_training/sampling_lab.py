import argparse
import random
import math

from collections import Counter

from character_tokenizer import CharacterTokenizer
from bigram_model import BigramModel
from sampling import get_probabilities, sample_token


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--corpus",
        default="hello world"
    )

    parser.add_argument(
        "--input",
        default=None
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=10000
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if len(args.corpus) < 2:
        parser.error("Corpus must contain at least 2 characters")

    if not args.corpus.isascii():
        parser.error("Only ASCII corpus is supported in this lab")

    if args.samples <= 0 or args.epochs <= 0:
        parser.error("Samples and epochs must be positive")

    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("Invalid temperature")

    # 1. Tokenizer
    tokenizer = CharacterTokenizer(args.corpus)

    token_ids = tokenizer.encode(args.corpus)

    input_char = (
        args.input
        if args.input is not None
        else args.corpus[0]
    )

    if input_char not in tokenizer.char_to_id:
        parser.error("Input character is not in vocabulary")

    # 2. 학습 데이터 생성
    examples = list(
        zip(token_ids[:-1], token_ids[1:])
    )

    # 3. Bigram 모델 학습
    model = BigramModel(tokenizer.vocab_size)

    initial_loss = model.evaluate(examples)

    for _ in range(args.epochs):

        model.train_epoch(
            examples,
            learning_rate=1.0
        )

    final_loss = model.evaluate(examples)

    # 4. 추론
    input_id = tokenizer.encode(input_char)[0]

    logits = model.forward(input_id)

    probabilities = get_probabilities(
        logits,
        args.temperature
    )

    # 5. Sampling
    rng = random.Random(args.seed)

    counts = Counter()

    preview = []

    for i in range(args.samples):

        selected_id = sample_token(
            probabilities,
            rng
        )

        counts[selected_id] += 1

        if i < 50:

            preview.append(
                tokenizer.decode([selected_id])
            )

    # 6. 학습 결과
    print("=== MODEL ===")

    print(f"Corpus: {args.corpus!r}")
    print(f"Vocab Size: {tokenizer.vocab_size}")
    print(f"Training Examples: {len(examples)}")
    print(f"Epochs: {args.epochs}")
    print(f"Initial Loss: {initial_loss:.6f}")
    print(f"Final Loss: {final_loss:.6f}")
    print(f"Training PPL: {math.exp(final_loss):.6f}")

    # 7. Sampling 결과
    print("\n=== SAMPLING ===")

    print(f"Input: {input_char!r}")
    print(f"Temperature: {args.temperature}")
    print(f"Samples: {args.samples}")
    print(f"Seed: {args.seed}")

    print(
        "\nChar | Expected | Observed | Count"
    )

    print("-" * 45)

    total_difference = 0.0

    for token_id, expected in enumerate(probabilities):

        char = tokenizer.decode([token_id])

        count = counts[token_id]

        observed = count / args.samples

        total_difference += abs(
            expected - observed
        )

        print(
            f"{char!r:4s} | "
            f"{expected * 100:7.3f}% | "
            f"{observed * 100:7.3f}% | "
            f"{count:5d}"
        )

    # 8. 통계적 차이
    tv_distance = total_difference / 2

    print("\n=== RESULT ===")

    print(f"Sampled Tokens: {sum(counts.values())}")
    print(f"Unique Tokens: {len(counts)}")
    print(f"TV Distance: {tv_distance:.6f}")

    print(
        f"First 50 Samples: {''.join(preview)!r}"
    )


if __name__ == "__main__":
    main()