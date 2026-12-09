import argparse
import math
import random

from character_tokenizer import CharacterTokenizer
from bigram_model import BigramModel
from neural_model import NeuralLanguageModel
from sampling import get_probabilities, sample_token
from softmax import softmax


CONTEXT_SIZE = 3
EMBEDDING_DIM = 4
HIDDEN_SIZE = 16
LEARNING_RATE = 1.0


def build_examples(token_ids):

    return [
        (
            token_ids[i:i + CONTEXT_SIZE],
            token_ids[i + CONTEXT_SIZE]
        )

        for i in range(
            len(token_ids) - CONTEXT_SIZE
        )
    ]


def to_bigram_examples(examples):

    return [
        (context[-1], target)
        for context, target in examples
    ]


def generate(
    model,
    tokenizer,
    prompt,
    tokens,
    temperature,
    seed,
    neural=False
):

    ids = tokenizer.encode(prompt)

    rng = random.Random(seed)

    for _ in range(tokens):

        if neural:

            context = ids[-CONTEXT_SIZE:]

            logits = model.forward(context)[2]

        else:

            logits = model.forward(ids[-1])

        probabilities = get_probabilities(
            logits,
            temperature
        )

        next_id = sample_token(
            probabilities,
            rng
        )

        ids.append(next_id)

    return tokenizer.decode(ids)


def print_evaluation(
    name,
    bigram,
    neural,
    examples
):

    bigram_loss = bigram.evaluate(
        to_bigram_examples(examples)
    )

    neural_loss = neural.evaluate(examples)

    print(f"\n=== {name} ===")

    print(f"Examples: {len(examples)}")

    print(f"Bigram Loss: {bigram_loss:.6f}")
    print(f"Neural Loss: {neural_loss:.6f}")

    print(f"Bigram PPL: {math.exp(bigram_loss):.6f}")
    print(f"Neural PPL: {math.exp(neural_loss):.6f}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--corpus",
        default="hello world"
    )

    parser.add_argument(
        "--validation",
        default=None
    )

    parser.add_argument("--prompt", default=None)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if len(args.corpus) <= CONTEXT_SIZE:
        parser.error("Corpus is too short")

    if not args.corpus.isascii():
        parser.error("Only ASCII corpus is supported")

    if args.epochs <= 0 or args.tokens <= 0:
        parser.error("Invalid epochs or tokens")

    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("Invalid temperature")

    # Tokenizer
    tokenizer = CharacterTokenizer(args.corpus)

    prompt = (
        args.prompt
        if args.prompt is not None
        else args.corpus[:CONTEXT_SIZE]
    )

    if len(prompt) < CONTEXT_SIZE:
        parser.error("Prompt requires at least 3 characters")

    if set(prompt) - set(tokenizer.vocab):
        parser.error("Unknown prompt characters")

    # 학습 데이터
    examples = build_examples(
        tokenizer.encode(args.corpus)
    )

    bigram_examples = to_bigram_examples(examples)

    # 별도 검증 데이터
    validation_examples = None

    if args.validation is not None:

        if len(args.validation) <= CONTEXT_SIZE:
            parser.error("Validation text is too short")

        if set(args.validation) - set(tokenizer.vocab):
            parser.error("Unknown validation characters")

        validation_examples = build_examples(
            tokenizer.encode(args.validation)
        )

    # 모델 생성
    bigram = BigramModel(tokenizer.vocab_size)

    neural = NeuralLanguageModel(
        tokenizer.vocab_size,
        CONTEXT_SIZE,
        EMBEDDING_DIM,
        HIDDEN_SIZE,
        args.seed
    )

    vocab_size = tokenizer.vocab_size

    neural_parameters = (
        vocab_size * EMBEDDING_DIM
        + CONTEXT_SIZE * EMBEDDING_DIM * HIDDEN_SIZE
        + HIDDEN_SIZE
        + HIDDEN_SIZE * vocab_size
        + vocab_size
    )

    print("=== MODEL ===")

    print(f"Corpus: {args.corpus!r}")
    print(f"Vocab Size: {vocab_size}")
    print(f"Context Size: {CONTEXT_SIZE}")
    print(f"Training Examples: {len(examples)}")

    print(f"Bigram Parameters: {vocab_size ** 2}")
    print(f"Neural Parameters: {neural_parameters}")
    print(f"Neural FP32 Size: {neural_parameters * 4} B")

    print("\n=== TRAINING ===")

    print(
        f"Epoch: {0:4d} | "
        f"Bigram: {bigram.evaluate(bigram_examples):.6f} | "
        f"Neural: {neural.evaluate(examples):.6f}"
    )

    # 학습
    for epoch in range(1, args.epochs + 1):

        bigram_loss = bigram.train_epoch(
            bigram_examples,
            LEARNING_RATE
        )

        neural_loss = neural.train_epoch(
            examples,
            LEARNING_RATE
        )

        if epoch in [1, 10, 100, 500, 1000] or epoch == args.epochs:

            print(
                f"Epoch: {epoch:4d} | "
                f"Bigram: {bigram_loss:.6f} | "
                f"Neural: {neural_loss:.6f}"
            )

    # 학습 데이터 평가
    print_evaluation(
        "TRAIN EVALUATION",
        bigram,
        neural,
        examples
    )

    # 검증 데이터 평가
    if validation_examples is not None:

        print_evaluation(
            "VALIDATION EVALUATION",
            bigram,
            neural,
            validation_examples
        )

    # 다음 토큰 예측 비교
    print("\n=== CONTEXT PREDICTION ===")

    for context, target in examples[:10]:

        text = tokenizer.decode(context)

        bigram_probs = bigram.predict(
            context[-1]
        )

        neural_probs = softmax(
            neural.forward(context)[2]
        )

        bigram_id = max(
            range(vocab_size),
            key=lambda i: bigram_probs[i]
        )

        neural_id = max(
            range(vocab_size),
            key=lambda i: neural_probs[i]
        )

        print(
            f"Context: {text!r} | "
            f"Target: {tokenizer.decode([target])!r} | "
            f"Bigram: {tokenizer.decode([bigram_id])!r} | "
            f"Neural: {tokenizer.decode([neural_id])!r}"
        )

    # 실제 텍스트 생성
    print("\n=== GENERATION ===")

    print(f"Prompt: {prompt!r}")
    print(f"Temperature: {args.temperature}")

    print(
        "Bigram:",
        repr(generate(
            bigram,
            tokenizer,
            prompt,
            args.tokens,
            args.temperature,
            args.seed
        ))
    )

    print(
        "Neural:",
        repr(generate(
            neural,
            tokenizer,
            prompt,
            args.tokens,
            args.temperature,
            args.seed,
            neural=True
        ))
    )


if __name__ == "__main__":
    main()