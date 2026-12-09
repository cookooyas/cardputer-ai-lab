import argparse
import json
import math
import random
import time

from pathlib import Path

from character_tokenizer import CharacterTokenizer
from transformer_model import TransformerLanguageModel

from transformer_trainer import (
    named_parameters,
    loss_and_gradients,
    AdamOptimizer,
    evaluate
)

from transformer_gradients_lab import check_gradients

from cross_entropy import cross_entropy


ROOT = Path(__file__).resolve().parents[1]


def read_dataset(path):

    text = Path(path).read_text(
        encoding="utf-8-sig"
    ).strip()

    if not text:
        raise ValueError(f"Empty dataset: {path}")

    if not text.isascii():
        raise ValueError(
            f"Non-ASCII characters: {path}"
        )

    return text


def make_examples(text, tokenizer, context_size):

    examples = []

    for line in text.splitlines():

        if not line.strip():
            continue

        # 줄바꿈도 학습 대상에 포함
        ids = tokenizer.encode(
            line.strip() + "\n"
        )

        for start in range(
            0,
            len(ids) - 1,
            context_size
        ):

            window = ids[
                start:start + context_size + 1
            ]

            inputs = window[:-1]
            targets = window[1:]

            if inputs:

                examples.append(
                    (inputs, targets)
                )

    if not examples:
        raise ValueError("No training examples")

    return examples


def full_gradient_check():

    # 작은 모델의 모든 가중치를 수치 미분으로 검증
    model = TransformerLanguageModel(
        vocab_size=4,
        embedding_dim=4,
        num_heads=2,
        hidden_dim=8,
        num_layers=2,
        context_size=8,
        seed=42
    )

    # 동일 토큰의 Embedding 기울기 누적도 확인
    inputs = [0, 1, 0]
    targets = [1, 0, 2]

    loss, gradients = loss_and_gradients(
        model,
        inputs,
        targets
    )

    def objective():

        logits = model.forward(inputs)

        return sum(
            cross_entropy(row, target)

            for row, target in zip(
                logits,
                targets
            )

        ) / len(targets)

    params = named_parameters(model)

    pairs = []

    for name, matrix in params.items():

        pairs.extend(
            zip(matrix, gradients[name])
        )

    count, error = check_gradients(
        objective,
        pairs
    )

    loss_error = abs(loss - objective())

    passed = (
        error < 1e-6
        and loss_error < 1e-12
        and count == model.parameter_count
    )

    print("=== FULL TRANSFORMER GRADIENT CHECK ===")

    print(f"Layers: {model.num_layers}")
    print(f"Model Parameters: {model.parameter_count}")
    print(f"Checked Parameters: {count}")
    print(f"Loss Error: {loss_error:.12e}")
    print(f"Max Gradient Error: {error:.12e}")

    print(
        f"Test: {'PASS' if passed else 'FAIL'}"
    )

    if not passed:
        raise SystemExit(1)


def generate_text(
    model,
    tokenizer,
    prompt,
    tokens,
    temperature,
    seed
):

    prompt_ids = tokenizer.encode(prompt)

    ids = model.generate(
        prompt_ids,
        max_new_tokens=tokens,
        temperature=temperature,
        rng=random.Random(seed)
    )

    return tokenizer.decode(ids)


def print_metrics(epoch, train, validation):

    print(
        f"Epoch: {epoch:4d} | "
        f"Train Loss: {train['loss']:.6f} | "
        f"Val Loss: {validation['loss']:.6f} | "
        f"Train PPL: {train['perplexity']:.4f} | "
        f"Val PPL: {validation['perplexity']:.4f} | "
        f"Train Acc: {train['accuracy'] * 100:.2f}% | "
        f"Val Acc: {validation['accuracy'] * 100:.2f}%"
    )


def save_checkpoint(
    path,
    model,
    tokenizer,
    config,
    epochs,
    metrics
):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {
        "format": "transformer-v1",
        "config": config,
        "vocab": tokenizer.vocab,
        "epochs": epochs,
        "metrics": metrics,
        "parameters": named_parameters(model)
    }

    path.write_text(
        json.dumps(
            checkpoint,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\n=== CHECKPOINT ===")

    print(f"Saved: {path}")
    print(f"File Size: {path.stat().st_size} B")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train",
        default=str(ROOT / "datasets/train.txt")
    )

    parser.add_argument(
        "--validation",
        default=str(ROOT / "datasets/validation.txt")
    )

    parser.add_argument(
        "--output",
        default=str(
            ROOT / "model_artifacts/transformer_checkpoint.json"
        )
    )

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--context", type=int, default=32)

    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--prompt", default="the ")
    parser.add_argument("--tokens", type=int, default=80)

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7
    )

    parser.add_argument(
        "--check-only",
        action="store_true"
    )

    args = parser.parse_args()

    if args.check_only:

        full_gradient_check()

        return

    if args.dim <= 0 or args.dim % 2 != 0:
        parser.error("Invalid dimension")

    if args.heads <= 0 or args.dim % args.heads != 0:
        parser.error("Invalid head count")

    if min(
        args.hidden,
        args.layers,
        args.context,
        args.epochs
    ) <= 0:
        parser.error("Invalid model or training size")

    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Invalid learning rate")

    if args.tokens < 0:
        parser.error("Invalid token count")

    if (
        not math.isfinite(args.temperature)
        or args.temperature < 0
    ):
        parser.error("Invalid temperature")

    # =====================================
    # DATASET
    # =====================================

    train_text = read_dataset(args.train)

    validation_text = read_dataset(
        args.validation
    )

    # Vocabulary는 학습 데이터만 사용하여 구성
    tokenizer = CharacterTokenizer(
        train_text + "\n"
    )

    unknown = (
        set(validation_text + args.prompt)
        - set(tokenizer.vocab)
    )

    if unknown:
        parser.error(
            f"Unknown characters: {sorted(unknown)}"
        )

    if not args.prompt:
        parser.error("Empty prompt")

    train_examples = make_examples(
        train_text,
        tokenizer,
        args.context
    )

    validation_examples = make_examples(
        validation_text,
        tokenizer,
        args.context
    )

    # =====================================
    # MODEL
    # =====================================

    config = {
        "vocab_size": tokenizer.vocab_size,
        "embedding_dim": args.dim,
        "num_heads": args.heads,
        "hidden_dim": args.hidden,
        "num_layers": args.layers,
        "context_size": args.context,
        "seed": args.seed
    }

    model = TransformerLanguageModel(
        **config
    )

    optimizer = AdamOptimizer(
        model,
        learning_rate=args.lr
    )

    # 초기 가중치 저장
    initial_params = {
        name: [
            row[:]
            for row in matrix
        ]

        for name, matrix in named_parameters(
            model
        ).items()
    }

    print("=== MODEL ===")

    print(f"Vocabulary: {tokenizer.vocab}")
    print(f"Vocabulary Size: {tokenizer.vocab_size}")
    print(f"Embedding Dim: {args.dim}")
    print(f"Heads: {args.heads}")
    print(f"Hidden Dim: {args.hidden}")
    print(f"Layers: {args.layers}")
    print(f"Context Size: {args.context}")
    print(f"Parameters: {model.parameter_count}")

    print(
        f"FP32 Weight Size: "
        f"{model.parameter_count * 4} B"
    )

    print("\n=== DATASET ===")

    print(f"Train Examples: {len(train_examples)}")

    print(
        f"Validation Examples: "
        f"{len(validation_examples)}"
    )

    print(
        f"Train Tokens: "
        f"{sum(len(y) for _, y in train_examples)}"
    )

    print(
        f"Validation Tokens: "
        f"{sum(len(y) for _, y in validation_examples)}"
    )

    print(f"Epochs: {args.epochs}")
    print(f"Learning Rate: {args.lr}")

    # =====================================
    # BEFORE TRAINING
    # =====================================

    before_train = evaluate(
        model,
        train_examples
    )

    before_validation = evaluate(
        model,
        validation_examples
    )

    before_text = generate_text(
        model,
        tokenizer,
        args.prompt,
        args.tokens,
        args.temperature,
        args.seed
    )

    print("\n=== TRAINING ===")

    print_metrics(
        0,
        before_train,
        before_validation
    )

    # =====================================
    # TRAINING LOOP
    # =====================================

    rng = random.Random(args.seed)

    order = list(
        range(len(train_examples))
    )

    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):

        rng.shuffle(order)

        for index in order:

            inputs, targets = train_examples[index]

            loss, gradients = loss_and_gradients(
                model,
                inputs,
                targets
            )

            if not math.isfinite(loss):
                raise RuntimeError("Non-finite loss")

            optimizer.step(gradients)

        if (
            epoch == 1
            or epoch % 5 == 0
            or epoch == args.epochs
        ):

            train_metrics = evaluate(
                model,
                train_examples
            )

            validation_metrics = evaluate(
                model,
                validation_examples
            )

            print_metrics(
                epoch,
                train_metrics,
                validation_metrics
            )

    elapsed = time.perf_counter() - start

    # =====================================
    # AFTER TRAINING
    # =====================================

    after_train = evaluate(
        model,
        train_examples
    )

    after_validation = evaluate(
        model,
        validation_examples
    )

    after_text = generate_text(
        model,
        tokenizer,
        args.prompt,
        args.tokens,
        args.temperature,
        args.seed
    )

    print("\n=== GENERATION BEFORE ===")
    print(before_text)

    print("\n=== GENERATION AFTER ===")
    print(after_text)

    # =====================================
    # PARAMETER UPDATE CHECK
    # =====================================

    print("\n=== PARAMETER UPDATE CHECK ===")

    total_changed = 0
    total_count = 0

    for name, matrix in named_parameters(
        model
    ).items():

        differences = [
            abs(value - initial_params[name][i][j])

            for i, row in enumerate(matrix)

            for j, value in enumerate(row)
        ]

        changed = sum(
            value > 1e-12
            for value in differences
        )

        total_changed += changed
        total_count += len(differences)

        print(
            f"{name:25s} | "
            f"Changed: {changed:5d}/{len(differences):5d} | "
            f"Max Delta: {max(differences):.6e}"
        )

    print("\n=== RESULT ===")

    print(
        f"Train Loss Before: "
        f"{before_train['loss']:.6f}"
    )

    print(
        f"Train Loss After: "
        f"{after_train['loss']:.6f}"
    )

    print(
        f"Validation Loss Before: "
        f"{before_validation['loss']:.6f}"
    )

    print(
        f"Validation Loss After: "
        f"{after_validation['loss']:.6f}"
    )

    print(
        f"Validation PPL Before: "
        f"{before_validation['perplexity']:.6f}"
    )

    print(
        f"Validation PPL After: "
        f"{after_validation['perplexity']:.6f}"
    )

    print(
        f"Updated Parameters: "
        f"{total_changed}/{total_count}"
    )

    print(
        f"Optimizer Steps: "
        f"{optimizer.step_count}"
    )

    print(f"Training Time: {elapsed:.3f} s")

    save_checkpoint(
        args.output,
        model,
        tokenizer,
        config,
        args.epochs,
        {
            "train": after_train,
            "validation": after_validation
        }
    )


if __name__ == "__main__":
    main()