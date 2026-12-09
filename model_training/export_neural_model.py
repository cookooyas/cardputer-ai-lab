import argparse
import struct

from pathlib import Path

from character_tokenizer import CharacterTokenizer
from neural_model import NeuralLanguageModel


CONTEXT_SIZE = 3
EMBEDDING_DIM = 4
HIDDEN_SIZE = 16


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--corpus", default="hello world")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--tokens", type=int, default=8)

    args = parser.parse_args()

    if len(args.corpus) <= CONTEXT_SIZE:
        parser.error("Corpus is too short")

    if not args.corpus.isascii() or "\0" in args.corpus:
        parser.error("Invalid ASCII corpus")

    if args.epochs <= 0 or args.tokens <= 0:
        parser.error("Invalid epochs or tokens")

    tokenizer = CharacterTokenizer(args.corpus)

    token_ids = tokenizer.encode(args.corpus)

    prompt = (
        args.prompt
        if args.prompt is not None
        else args.corpus[:CONTEXT_SIZE]
    )

    if len(prompt) < CONTEXT_SIZE:
        parser.error("Prompt is too short")

    if set(prompt) - set(tokenizer.vocab):
        parser.error("Unknown prompt characters")

    examples = [
        (
            token_ids[i:i + CONTEXT_SIZE],
            token_ids[i + CONTEXT_SIZE]
        )
        for i in range(
            len(token_ids) - CONTEXT_SIZE
        )
    ]

    model = NeuralLanguageModel(
        tokenizer.vocab_size,
        CONTEXT_SIZE,
        EMBEDDING_DIM,
        HIDDEN_SIZE,
        seed=42
    )

    print("=== TRAINING ===")

    for epoch in range(1, args.epochs + 1):

        loss = model.train_epoch(
            examples,
            learning_rate=1.0
        )

        if epoch in (1, 10, 100, 500, 1000) or epoch == args.epochs:

            print(
                f"Epoch: {epoch:4d} | "
                f"Loss: {loss:.6f}"
            )

    # 모델 설정 정보
    header = struct.pack(
        "<4s4I",
        b"NLM1",
        tokenizer.vocab_size,
        CONTEXT_SIZE,
        EMBEDDING_DIM,
        HIDDEN_SIZE
    )

    # Token ID 순서대로 문자 저장
    vocabulary = "".join(
        tokenizer.vocab
    ).encode("ascii")

    # 가중치를 순서대로 연결
    weights = []

    for row in model.embedding.weights:
        weights.extend(row)

    for row in model.w1:
        weights.extend(row)

    weights.extend(model.b1)

    for row in model.w2:
        weights.extend(row)

    weights.extend(model.b2)

    # FP32 바이너리 변환
    weight_data = struct.pack(
        f"<{len(weights)}f",
        *weights
    )

    path = Path(
        "model_artifacts/neural_model.bin"
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_bytes(
        header + vocabulary + weight_data
    )

    print("\n=== EXPORT ===")

    print(f"File: {path}")
    print(f"Parameters: {len(weights)}")
    print(f"Weight Size: {len(weight_data)} B")
    print(f"Model File Size: {path.stat().st_size} B")

    # Python 기준 생성 결과
    ids = tokenizer.encode(prompt)

    for _ in range(args.tokens):

        context = ids[-CONTEXT_SIZE:]

        logits = model.forward(context)[2]

        next_id = max(
            range(len(logits)),
            key=lambda i: logits[i]
        )

        ids.append(next_id)

    print("\n=== PYTHON REFERENCE ===")

    print(f"Prompt: {prompt!r}")
    print(f"Full Text: {tokenizer.decode(ids)!r}")


if __name__ == "__main__":
    main()