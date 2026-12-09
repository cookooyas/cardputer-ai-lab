from character_tokenizer import CharacterTokenizer


# 학습 원본 데이터
corpus = "hello world"

tokenizer = CharacterTokenizer(corpus)

token_ids = tokenizer.encode(corpus)


# 학습 데이터 생성
def build_examples(token_ids, context_size):

    if context_size <= 0:
        raise ValueError("Invalid context size")

    if len(token_ids) <= context_size:
        raise ValueError("Not enough tokens")

    examples = []

    for i in range(len(token_ids) - context_size):

        context = token_ids[i : i + context_size]

        target = token_ids[i + context_size]

        examples.append((context, target))

    return examples


# 학습 데이터 출력
def print_examples(context_size):

    examples = build_examples(
        token_ids,
        context_size
    )

    print(f"\n=== CONTEXT SIZE: {context_size} ===")

    print(f"Examples: {len(examples)}")

    for context, target in examples:

        input_text = tokenizer.decode(context)

        target_text = tokenizer.decode([target])

        print(
            f"{str(context):15s} -> {target} | "
            f"{input_text!r} -> {target_text!r}"
        )

    return examples


# 기본 정보 출력
print("=== CORPUS ===")

print(f"Text: {corpus}")
print(f"Vocab Size: {tokenizer.vocab_size}")
print(f"Tokens: {token_ids}")


# 문맥 크기별 데이터 생성
examples1 = print_examples(1)
examples3 = print_examples(3)
examples5 = print_examples(5)


# 결과 검증
passed = (
    len(examples1) == 10
    and len(examples3) == 8
    and len(examples5) == 6
    and examples3[0] == ([3, 2, 4], 4)
    and examples3[-1] == ([5, 6, 4], 1)
)

print(f"\nTest: {'PASS' if passed else 'FAIL'}")

if not passed:
    raise SystemExit(1)