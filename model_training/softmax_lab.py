import math

from character_tokenizer import CharacterTokenizer
from softmax import softmax


corpus = "hello world"

tokenizer = CharacterTokenizer(corpus)


# 가상의 신경망 출력값
logits = [
    -1.2,
    0.3,
    -0.5,
    0.1,
    3.8,
    1.2,
    -0.8,
    0.4
]


# 1. Softmax
probabilities = softmax(logits)


print("=== SOFTMAX ===")

print("Context: hel")
print(f"Vocab Size: {tokenizer.vocab_size}")

for token_id, (logit, probability) in enumerate(
    zip(logits, probabilities)
):

    char = tokenizer.decode([token_id])

    print(
        f"ID: {token_id} | "
        f"Char: {char!r:4s} | "
        f"Logit: {logit:5.1f} | "
        f"Probability: {probability:.6f} | "
        f"{probability * 100:.2f}%"
    )


# 2. 확률 합계 검증
probability_sum = sum(probabilities)

print(f"\nProbability Sum: {probability_sum:.8f}")


# 3. 가장 높은 확률의 Token ID 선택
predicted_id = max(
    range(len(probabilities)),
    key=lambda i: probabilities[i]
)

predicted_char = tokenizer.decode([predicted_id])

print("\n=== PREDICTION ===")

print(f"Predicted ID: {predicted_id}")
print(f"Predicted Char: {predicted_char}")
print(f"Generated Text: hel{predicted_char}")


# 4. 수치적 안정성 검증
normal = softmax([1.0, 2.0, 3.0])

large = softmax([1000.0, 1001.0, 1002.0])

stable = all(
    math.isclose(a, b, abs_tol=1e-9)
    for a, b in zip(normal, large)
)

print("\n=== NUMERICAL STABILITY ===")

print("Normal Logits:", [round(p, 6) for p in normal])
print("Large Logits: ", [round(p, 6) for p in large])

print(f"Stable: {'YES' if stable else 'NO'}")


# 5. 전체 검증
passed = (
    len(probabilities) == tokenizer.vocab_size
    and all(0.0 <= p <= 1.0 for p in probabilities)
    and math.isclose(probability_sum, 1.0, abs_tol=1e-9)
    and predicted_id == tokenizer.encode("l")[0]
    and stable
)

print(f"\nTest: {'PASS' if passed else 'FAIL'}")

if not passed:
    raise SystemExit(1)