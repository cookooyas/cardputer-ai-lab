
# Legacy entry point: shared engine modules remain in model_training/.
import sys as _legacy_sys
from pathlib import Path as _LegacyPath
_legacy_sys.path.insert(1, str(_LegacyPath(__file__).resolve().parents[1]))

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

from transformer_training_lab import (
    save_checkpoint,
    print_metrics
)

from sampling import (
    get_probabilities,
    sample_token
)

from prepare_tinystories import VOCAB


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "datasets/tinystories"

CHECKPOINT = (
    ROOT / "model_artifacts/tinystories_best.json"
)


def read_stories(path):

    stories = [
        line.strip()

        for line in path.read_text(
            encoding="utf-8-sig"
        ).splitlines()

        if line.strip()
    ]

    if not stories:
        raise ValueError(f"Empty dataset: {path}")

    return stories


def make_examples(
    stories,
    tokenizer,
    context_size,
    rng=None
):

    examples = []

    for story in stories:

        # BOS + Story + EOS
        ids = tokenizer.encode(
            "\n" + story + "\n"
        )

        start = 0

        # 학습 시 첫 번째 Window의 길이를 무작위화
        length = (
            rng.randint(1, context_size)
            if rng is not None
            else context_size
        )

        while start < len(ids) - 1:

            window = ids[
                start:start + length + 1
            ]

            inputs = window[:-1]
            targets = window[1:]

            if inputs:

                examples.append((
                    inputs,
                    targets
                ))

            start += len(inputs)

            length = context_size

    return examples


def generate_story(
    model,
    tokenizer,
    prompt,
    max_new_tokens,
    temperature,
    seed
):

    prompt = prompt.lower()

    unknown = (
        set(prompt) - set(tokenizer.vocab)
    )

    if unknown or "\n" in prompt:

        raise ValueError(
            "Invalid prompt characters"
        )

    ids = tokenizer.encode(
        "\n" + prompt
    )

    eos_id = tokenizer.encode("\n")[0]

    rng = random.Random(seed)

    generated = []

    start = time.perf_counter()

    for _ in range(max_new_tokens):

        context = ids[
            -model.context_size:
        ]

        logits = model.forward(context)[-1]

        probabilities = get_probabilities(
            logits,
            temperature
        )

        token_id = sample_token(
            probabilities,
            rng
        )

        if token_id == eos_id:
            break

        generated.append(token_id)

        ids.append(token_id)

    elapsed = time.perf_counter() - start

    return (
        prompt + tokenizer.decode(generated),
        len(generated),
        elapsed
    )


def print_generation(
    model,
    tokenizer,
    args
):

    text, count, elapsed = generate_story(
        model,
        tokenizer,
        args.prompt,
        args.tokens,
        args.temperature,
        args.seed
    )

    print(f"Prompt: {args.prompt!r}")
    print(f"Generated Tokens: {count}")
    print(f"Generation Time: {elapsed:.3f} s")
    print(text)


def load_checkpoint(path):

    data = json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )

    if data["format"] != "transformer-v1":
        raise ValueError("Invalid model format")

    tokenizer = CharacterTokenizer(
        "".join(data["vocab"])
    )

    if tokenizer.vocab != data["vocab"]:
        raise ValueError("Invalid vocabulary")

    model = TransformerLanguageModel(
        **data["config"]
    )

    if model.vocab_size != tokenizer.vocab_size:
        raise ValueError("Vocabulary size mismatch")

    params = named_parameters(model)

    stored = data["parameters"]

    if set(params) != set(stored):
        raise ValueError("Parameter name mismatch")

    for name, matrix in params.items():

        source = stored[name]

        if len(matrix) != len(source):

            raise ValueError(
                f"Invalid parameter shape: {name}"
            )

        for row, saved_row in zip(
            matrix,
            source
        ):

            if len(row) != len(saved_row):

                raise ValueError(
                    f"Invalid row shape: {name}"
                )

            if not all(
                math.isfinite(value)
                for value in saved_row
            ):

                raise ValueError(
                    f"Non-finite parameter: {name}"
                )

            # 기존 가중치 배열에 값 복원
            row[:] = saved_row

    return model, tokenizer, data


def print_split(name, stories, examples):

    tokens = sum(
        len(targets)

        for _, targets in examples
    )

    print(
        f"{name:12s} | "
        f"Stories: {len(stories):5d} | "
        f"Examples: {len(examples):6d} | "
        f"Tokens: {tokens:8d}"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--context", type=int, default=32)

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.003)

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--prompt",
        default="once upon a time"
    )

    parser.add_argument(
        "--tokens",
        type=int,
        default=100
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7
    )

    parser.add_argument(
        "--output",
        default=str(CHECKPOINT)
    )

    parser.add_argument(
        "--generate-only",
        action="store_true"
    )

    args = parser.parse_args()

    if args.tokens < 0:
        parser.error("Invalid generation size")

    if (
        not math.isfinite(args.temperature)
        or args.temperature < 0
    ):
        parser.error("Invalid temperature")

    # =====================================
    # 기존 모델 불러오기
    # =====================================

    if args.generate_only:

        model, tokenizer, data = load_checkpoint(
            args.output
        )

        print("=== LOADED MODEL ===")
        print(f"Checkpoint: {args.output}")
        print(f"Epoch: {data['epochs']}")
        print(f"Parameters: {model.parameter_count}")

        print("\n=== GENERATION ===")

        print_generation(
            model,
            tokenizer,
            args
        )

        return

    # =====================================
    # 학습 설정 검증
    # =====================================

    if args.dim <= 0 or args.dim % 2 != 0:
        parser.error("Invalid embedding dimension")

    if args.heads <= 0 or args.dim % args.heads != 0:
        parser.error("Invalid head count")

    if min(
        args.hidden,
        args.layers,
        args.context,
        args.epochs,
        args.patience
    ) <= 0:

        parser.error("Invalid training configuration")

    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Invalid learning rate")

    # =====================================
    # 데이터 로딩
    # =====================================

    train_stories = read_stories(
        DATA_DIR / "train.txt"
    )

    validation_stories = read_stories(
        DATA_DIR / "validation.txt"
    )

    test_stories = read_stories(
        DATA_DIR / "test.txt"
    )

    splits = [
        set(train_stories),
        set(validation_stories),
        set(test_stories)
    ]

    for i in range(len(splits)):

        for j in range(i + 1, len(splits)):

            if splits[i] & splits[j]:

                raise ValueError(
                    "Dataset overlap detected"
                )

    # 고정된 영어 문자 Vocabulary
    tokenizer = CharacterTokenizer(VOCAB)

    train_examples = make_examples(
        train_stories,
        tokenizer,
        args.context
    )

    validation_examples = make_examples(
        validation_stories,
        tokenizer,
        args.context
    )

    test_examples = make_examples(
        test_stories,
        tokenizer,
        args.context
    )

    # =====================================
    # 모델 초기화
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

    print("=== MODEL ===")

    print(f"Vocabulary Size: {tokenizer.vocab_size}")
    print(f"Embedding Dim: {args.dim}")
    print(f"Attention Heads: {args.heads}")
    print(f"Hidden Dim: {args.hidden}")
    print(f"Layers: {args.layers}")
    print(f"Context Size: {args.context}")
    print(f"Parameters: {model.parameter_count}")

    print(
        f"FP32 Weight Size: "
        f"{model.parameter_count * 4} B"
    )

    print("\n=== DATASET ===")

    print_split(
        "Train",
        train_stories,
        train_examples
    )

    print_split(
        "Validation",
        validation_stories,
        validation_examples
    )

    print_split(
        "Test",
        test_stories,
        test_examples
    )

    print(f"Epochs: {args.epochs}")
    print(f"Patience: {args.patience}")

    # =====================================
    # 학습 전 평가
    # =====================================

    print("\n=== GENERATION BEFORE ===")

    print_generation(
        model,
        tokenizer,
        args
    )

    train_metrics = evaluate(
        model,
        train_examples
    )

    validation_metrics = evaluate(
        model,
        validation_examples
    )

    print("\n=== TRAINING ===")

    print_metrics(
        0,
        train_metrics,
        validation_metrics
    )

    best_loss = validation_metrics["loss"]

    best_epoch = 0
    stale_epochs = 0

    # 초기 모델도 후보로 저장
    save_checkpoint(
        args.output,
        model,
        tokenizer,
        config,
        best_epoch,
        {
            "train": train_metrics,
            "validation": validation_metrics
        }
    )

    rng = random.Random(args.seed)

    start = time.perf_counter()

    # =====================================
    # 학습 반복
    # =====================================

    for epoch in range(1, args.epochs + 1):

        epoch_start = time.perf_counter()

        # 매 Epoch마다 Window 경계 변경
        examples = make_examples(
            train_stories,
            tokenizer,
            args.context,
            rng=rng
        )

        rng.shuffle(examples)

        for step, (inputs, targets) in enumerate(
            examples,
            start=1
        ):

            loss, gradients = loss_and_gradients(
                model,
                inputs,
                targets
            )

            if not math.isfinite(loss):

                raise RuntimeError(
                    "Non-finite training loss"
                )

            optimizer.step(gradients)

            if (
                step % 200 == 0
                or step == len(examples)
            ):

                print(
                    f"Epoch {epoch} | "
                    f"Step {step}/{len(examples)} | "
                    f"Step Loss: {loss:.6f}",
                    flush=True
                )

        # 고정된 평가 Window 사용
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

        # =================================
        # Best Checkpoint
        # =================================

        if validation_metrics["loss"] < best_loss:

            best_loss = validation_metrics["loss"]

            best_epoch = epoch

            stale_epochs = 0

            save_checkpoint(
                args.output,
                model,
                tokenizer,
                config,
                epoch,
                {
                    "train": train_metrics,
                    "validation": validation_metrics
                }
            )

            print(f"Best Checkpoint: Epoch {epoch}")

        else:

            stale_epochs += 1

            print(
                f"No Improvement: "
                f"{stale_epochs}/{args.patience}"
            )

        epoch_elapsed = (
            time.perf_counter() - epoch_start
        )

        print(f"Epoch Time: {epoch_elapsed:.3f} s")

        # =================================
        # Early Stopping
        # =================================

        if stale_epochs >= args.patience:

            print("Early Stopping")

            break

    elapsed = time.perf_counter() - start

    # =====================================
    # 가장 성능이 좋았던 모델 복원
    # =====================================

    model, tokenizer, data = load_checkpoint(
        args.output
    )

    print("\n=== BEST MODEL ===")
    print(f"Best Epoch: {best_epoch}")
    print(f"Best Validation Loss: {best_loss:.6f}")
    print(f"Optimizer Steps: {optimizer.step_count}")
    print(f"Training Time: {elapsed:.3f} s")

    # =====================================
    # 최종 Test Dataset 평가
    # =====================================

    test_metrics = evaluate(
        model,
        test_examples
    )

    print("\n=== TEST RESULT ===")

    print(
        f"Test Loss: "
        f"{test_metrics['loss']:.6f}"
    )

    print(
        f"Test PPL: "
        f"{test_metrics['perplexity']:.6f}"
    )

    print(
        f"Test Accuracy: "
        f"{test_metrics['accuracy'] * 100:.2f}%"
    )

    print("\n=== GENERATION AFTER ===")

    print_generation(
        model,
        tokenizer,
        args
    )


if __name__ == "__main__":
    main()