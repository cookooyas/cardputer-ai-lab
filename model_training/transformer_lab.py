import argparse
import math
import random
import time

from character_tokenizer import CharacterTokenizer
from transformer_model import TransformerLanguageModel
from sampling import get_probabilities


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--text", default="hello world")
    parser.add_argument("--prompt", default="hel")
    parser.add_argument("--dim", type=int, default=8)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--context", type=int, default=32)
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if not args.text or not args.text.isascii():
        parser.error("Invalid ASCII text")

    if not args.prompt or not args.prompt.isascii():
        parser.error("Invalid prompt")

    if args.dim <= 0 or args.dim % 2 != 0:
        parser.error("Invalid embedding dimension")

    if args.heads <= 0 or args.dim % args.heads != 0:
        parser.error("Invalid head count")

    if args.layers <= 0 or args.context <= 0:
        parser.error("Invalid layer or context size")

    if args.tokens < 0:
        parser.error("Invalid generation length")

    if (
        not math.isfinite(args.temperature)
        or args.temperature < 0
    ):
        parser.error("Invalid temperature")

    hidden_dim = (
        args.hidden
        if args.hidden is not None
        else args.dim * 4
    )

    if hidden_dim <= 0:
        parser.error("Invalid hidden dimension")

    # 1. Tokenizer
    tokenizer = CharacterTokenizer(args.text)

    unknown = set(args.prompt) - set(tokenizer.vocab)

    if unknown:
        parser.error(
            f"Unknown prompt characters: {sorted(unknown)}"
        )

    token_ids = tokenizer.encode(args.text)

    prompt_ids = tokenizer.encode(args.prompt)

    # 2. Transformer Model
    model = TransformerLanguageModel(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=args.dim,
        num_heads=args.heads,
        hidden_dim=hidden_dim,
        num_layers=args.layers,
        context_size=args.context,
        seed=args.seed
    )

    print("=== MODEL ===")

    print(f"Vocabulary: {tokenizer.vocab}")
    print(f"Vocabulary Size: {tokenizer.vocab_size}")
    print(f"Embedding Dim: {args.dim}")
    print(f"Heads: {args.heads}")
    print(f"Hidden Dim: {hidden_dim}")
    print(f"Transformer Layers: {args.layers}")
    print(f"Context Size: {args.context}")
    print("Trained: False")

    # 3. 파라미터 분석
    print("\n=== PARAMETERS ===")

    print(
        f"Embedding: "
        f"{model.embedding_parameters}"
    )

    for i, block in enumerate(model.blocks):

        print(
            f"Block {i + 1}: "
            f"{block.parameter_count}"
        )

    print(
        f"LM Head: "
        f"{model.lm_head_parameters}"
    )

    print(
        f"Total Parameters: "
        f"{model.parameter_count}"
    )

    print(
        f"Total FP32 Weight Size: "
        f"{model.parameter_count * 4} B"
    )

    # 4. 전체 순전파
    context = token_ids[-args.context:]

    logits = model.forward(context)

    # 5. Prefix Consistency 검증
    max_prefix_error = 0.0

    for length in range(1, len(context) + 1):

        prefix_logits = model.forward(
            context[:length]
        )

        error = max(
            abs(a - b)

            for a, b in zip(
                prefix_logits[-1],
                logits[length - 1]
            )
        )

        max_prefix_error = max(
            max_prefix_error,
            error
        )

    # 6. 다음 토큰 예측
    prompt_logits = model.forward(
        prompt_ids[-args.context:]
    )[-1]

    probabilities = get_probabilities(
        prompt_logits,
        args.temperature
    )

    print("\n=== NEXT TOKEN PREDICTION ===")

    print(f"Prompt: {args.prompt!r}")
    print(f"Temperature: {args.temperature}")

    ranked = sorted(
        enumerate(probabilities),
        key=lambda item: item[1],
        reverse=True
    )

    for token_id, probability in ranked:

        char = tokenizer.decode([token_id])

        print(
            f"Token: {char!r:4s} | "
            f"Logit: {prompt_logits[token_id]:9.6f} | "
            f"Probability: {probability * 100:7.3f}%"
        )

    # 7. 실제 문자열 생성
    start = time.perf_counter()

    generated_ids = model.generate(
        prompt_ids,
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        rng=random.Random(args.seed)
    )

    elapsed = time.perf_counter() - start

    generated_text = tokenizer.decode(
        generated_ids[len(prompt_ids):]
    )

    full_text = tokenizer.decode(
        generated_ids
    )

    new_tokens = (
        len(generated_ids)
        - len(prompt_ids)
    )

    print("\n=== GENERATION ===")

    print(f"Prompt: {args.prompt!r}")
    print(f"Generated: {generated_text!r}")
    print(f"Full Text: {full_text!r}")
    print(f"New Tokens: {new_tokens}")

    print(f"Time: {elapsed:.6f} s")

    if elapsed > 0:

        print(
            f"Speed: "
            f"{new_tokens / elapsed:.2f} tokens/s"
        )

    # 8. 최종 검증
    non_finite_count = sum(
        not math.isfinite(value)

        for row in logits

        for value in row
    )

    probability_error = abs(
        sum(probabilities) - 1.0
    )

    print("\n=== RESULT ===")

    print(
        f"Logits Shape: "
        f"{len(logits)} x {model.vocab_size}"
    )

    print(
        f"Max Prefix Error: "
        f"{max_prefix_error:.12e}"
    )

    print(
        f"Probability Sum Error: "
        f"{probability_error:.12e}"
    )

    print(
        f"Non-Finite Logits: "
        f"{non_finite_count}"
    )


if __name__ == "__main__":
    main()