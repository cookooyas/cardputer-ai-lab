import argparse
import random
import math
import time

from character_tokenizer import CharacterTokenizer
from bigram_model import BigramModel
from generation import generate_tokens


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--corpus", default="hello world")
    parser.add_argument("--prompt", default=None)

    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=1.0)

    parser.add_argument("--tokens", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=3)

    args = parser.parse_args()

    # 입력 검증
    if len(args.corpus) < 2:
        parser.error("Corpus must contain at least 2 characters")

    if not args.corpus.isascii():
        parser.error("Only ASCII corpus is supported")

    if args.epochs <= 0 or args.tokens <= 0 or args.runs <= 0:
        parser.error("Epochs, tokens and runs must be positive")

    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("Invalid temperature")

    prompt = (
        args.prompt
        if args.prompt is not None
        else args.corpus[0]
    )

    if not prompt:
        parser.error("Prompt must not be empty")

    # 1. Tokenizer
    tokenizer = CharacterTokenizer(args.corpus)

    unknown = sorted(
        set(prompt) - set(tokenizer.vocab)
    )

    if unknown:
        parser.error(f"Unknown characters: {unknown}")

    token_ids = tokenizer.encode(args.corpus)

    prompt_ids = tokenizer.encode(prompt)

    # 2. Dataset
    examples = list(
        zip(token_ids[:-1], token_ids[1:])
    )

    # 3. 모델 학습
    model = BigramModel(tokenizer.vocab_size)

    initial_loss = model.evaluate(examples)

    training_start = time.perf_counter()

    for _ in range(args.epochs):

        model.train_epoch(
            examples,
            learning_rate=1.0
        )

    training_elapsed = (
        time.perf_counter() - training_start
    )

    final_loss = model.evaluate(examples)

    # 4. 모델 학습 결과
    print("=== MODEL ===")

    print(f"Corpus: {args.corpus!r}")
    print(f"Vocab Size: {tokenizer.vocab_size}")
    print(f"Parameters: {tokenizer.vocab_size ** 2}")
    print(f"Epochs: {args.epochs}")
    print(f"Initial Loss: {initial_loss:.6f}")
    print(f"Final Loss: {final_loss:.6f}")
    print(f"Training PPL: {math.exp(final_loss):.6f}")
    print(f"Training Time: {training_elapsed:.6f} s")

    # 5. 추론 설정
    print("\n=== GENERATION ===")

    print(f"Prompt: {prompt!r}")
    print(f"Prompt IDs: {prompt_ids}")
    print(f"Temperature: {args.temperature}")
    print(f"Max New Tokens: {args.tokens}")
    print(f"Seed: {args.seed}")

    rng = random.Random(args.seed)

    # 6. 반복 생성
    for run in range(1, args.runs + 1):

        start = time.perf_counter()

        generated_ids = generate_tokens(
            model=model,
            prompt_ids=prompt_ids,
            max_new_tokens=args.tokens,
            temperature=args.temperature,
            rng=rng
        )

        generated_text = tokenizer.decode(
            generated_ids
        )

        elapsed = time.perf_counter() - start

        total_text = prompt + generated_text

        tokens_per_second = (
            len(generated_ids) / elapsed
            if elapsed > 0
            else 0.0
        )

        print(f"\n--- RUN {run} ---")

        print(f"Prompt: {prompt!r}")
        print(f"Generated: {generated_text!r}")
        print(f"Full Text: {total_text!r}")
        print(f"Generated IDs: {generated_ids}")
        print(f"New Tokens: {len(generated_ids)}")
        print(f"Time: {elapsed:.6f} s")
        print(f"Tokens/s: {tokens_per_second:.2f}")


if __name__ == "__main__":
    main()