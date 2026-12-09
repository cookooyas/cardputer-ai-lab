import math

from character_tokenizer import CharacterTokenizer
from softmax import softmax
from cross_entropy import cross_entropy


corpus = "hello world"

tokenizer = CharacterTokenizer(corpus)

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

probabilities = softmax(logits)


# 1. 정답별 Loss 계산
print("=== CROSS ENTROPY ===")
print("Context: hel")

for char in ["l", "o", "d"]:

    target_id = tokenizer.encode(char)[0]

    probability = probabilities[target_id]

    loss = cross_entropy(logits, target_id)

    print(
        f"Target: {char} | "
        f"ID: {target_id} | "
        f"P: {probability:.6f} | "
        f"Loss: {loss:.6f}"
    )


# 2. 학습되지 않은 초기 모델 가정
uniform_logits = [0.0] * tokenizer.vocab_size

target_id = tokenizer.encode("l")[0]

initial_loss = cross_entropy(
    uniform_logits,
    target_id
)

current_loss = cross_entropy(
    logits,
    target_id
)

print("\n=== LOSS COMPARISON ===")

print(f"Initial Loss: {initial_loss:.6f}")
print(f"Current Loss: {current_loss:.6f}")


# 3. 기존 Softmax 기반 계산과 비교
reference_loss = -math.log(
    probabilities[target_id]
)

print("\n=== REFERENCE CHECK ===")

print(f"Softmax + Log: {reference_loss:.6f}")
print(f"Direct Logits: {current_loss:.6f}")


# 4. 수치적 안정성 검증
extreme_logits = [1000.0, -1000.0]

extreme_probabilities = softmax(extreme_logits)

extreme_loss = cross_entropy(
    extreme_logits,
    1
)

print("\n=== NUMERICAL STABILITY ===")

print(f"Logits: {extreme_logits}")
print(f"Probabilities: {extreme_probabilities}")
print(f"Target ID: 1")
print(f"Loss: {extreme_loss:.6f}")


# 5. 전체 검증
passed = (
    current_loss < initial_loss
    and math.isclose(
        initial_loss,
        math.log(tokenizer.vocab_size),
        abs_tol=1e-9
    )
    and math.isclose(
        reference_loss,
        current_loss,
        abs_tol=1e-9
    )
    and math.isclose(
        extreme_loss,
        2000.0,
        abs_tol=1e-9
    )
)

print(f"\nTest: {'PASS' if passed else 'FAIL'}")

if not passed:
    raise SystemExit(1)