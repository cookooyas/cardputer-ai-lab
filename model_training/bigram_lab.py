import math

from character_tokenizer import CharacterTokenizer
from bigram_model import BigramModel


# 1. 학습 환경 설정
CORPUS = "hello world"

EPOCHS = 1000

LEARNING_RATE = 1.0


# 2. Tokenizer 생성
tokenizer = CharacterTokenizer(CORPUS)

token_ids = tokenizer.encode(CORPUS)


# 3. Bigram 학습 데이터 생성
examples = []

for i in range(len(token_ids) - 1):

    input_id = token_ids[i]

    target_id = token_ids[i + 1]

    examples.append((input_id, target_id))


# 4. 모델 생성
model = BigramModel(tokenizer.vocab_size)

initial_loss = model.evaluate(examples)


print("=== BIGRAM MODEL ===")

print(f"Corpus: {CORPUS}")
print(f"Vocab Size: {tokenizer.vocab_size}")
print(f"Training Examples: {len(examples)}")

parameter_count = tokenizer.vocab_size ** 2

print(f"Parameters: {parameter_count}")
print(f"FP32 Model Size: {parameter_count * 4} B")
print(f"Learning Rate: {LEARNING_RATE}")


# 5. 모델 학습
print("\n=== TRAINING ===")

print(f"Epoch: {0:4d} | Loss: {initial_loss:.6f}")

for epoch in range(1, EPOCHS + 1):

    loss = model.train_epoch(
        examples,
        LEARNING_RATE
    )

    if epoch in [1, 10, 100, 500, 1000]:

        print(
            f"Epoch: {epoch:4d} | "
            f"Loss: {loss:.6f}"
        )


# 6. 학습된 확률 분포 출력
def print_prediction(char):

    input_id = tokenizer.encode(char)[0]

    probabilities = model.predict(input_id)

    print(f"\nInput: {char!r}")

    for token_id, probability in enumerate(probabilities):

        target_char = tokenizer.decode([token_id])

        print(
            f"  {target_char!r:4s} -> "
            f"{probability * 100:7.3f}%"
        )


print("\n=== PREDICTION ===")

for char in ["h", "e", "l", "o", "d"]:

    print_prediction(char)


# 7. 검증
final_loss = model.evaluate(examples)

h_probs = model.predict(tokenizer.encode("h")[0])

e_probs = model.predict(tokenizer.encode("e")[0])

l_probs = model.predict(tokenizer.encode("l")[0])

o_probs = model.predict(tokenizer.encode("o")[0])

d_probs = model.predict(tokenizer.encode("d")[0])


def prob(probabilities, char):

    token_id = tokenizer.encode(char)[0]

    return probabilities[token_id]


passed = (
    final_loss < 0.5
    and final_loss < initial_loss
    and prob(h_probs, "e") > 0.98
    and prob(e_probs, "l") > 0.98
    and math.isclose(
        prob(l_probs, "l"),
        prob(l_probs, "o"),
        abs_tol=1e-9
    )
    and math.isclose(
        prob(l_probs, "l"),
        prob(l_probs, "d"),
        abs_tol=1e-9
    )
    and 0.32 < prob(l_probs, "l") < 0.34
    and 0.49 < prob(o_probs, "r") < 0.5
    and all(
        math.isclose(p, 0.125, abs_tol=1e-9)
        for p in d_probs
    )
)


print("\n=== RESULT ===")

print(f"Initial Loss: {initial_loss:.6f}")
print(f"Final Loss: {final_loss:.6f}")

reduction = (
    (initial_loss - final_loss)
    / initial_loss * 100
)

print(f"Loss Reduction: {reduction:.2f}%")

print(f"Test: {'PASS' if passed else 'FAIL'}")

if not passed:
    raise SystemExit(1)