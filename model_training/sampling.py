import math
import random

from softmax import softmax


def get_probabilities(logits, temperature=1.0):

    if not logits:
        raise ValueError("Logits are empty")

    if not all(math.isfinite(x) for x in logits):
        raise ValueError("Invalid logits")

    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("Invalid temperature")

    # Temperature 0: Argmax
    if temperature == 0:

        best_id = max(
            range(len(logits)),
            key=lambda i: logits[i]
        )

        return [
            1.0 if i == best_id else 0.0
            for i in range(len(logits))
        ]

    # 수치적 안정성을 위한 최댓값 차감
    max_logit = max(logits)

    scaled_logits = [
        (value - max_logit) / temperature
        for value in logits
    ]

    return softmax(scaled_logits)


def sample_token(probabilities, rng=None):

    if not probabilities:
        raise ValueError("Probabilities are empty")

    if any(
        not math.isfinite(p) or p < 0
        for p in probabilities
    ):
        raise ValueError("Invalid probabilities")

    total = sum(probabilities)

    if not math.isclose(total, 1.0, abs_tol=1e-9):
        raise ValueError("Invalid probability sum")

    if rng is None:
        rng = random

    # 0부터 total 미만의 난수 생성
    threshold = rng.random() * total

    cumulative = 0.0

    last_positive_id = 0

    for token_id, probability in enumerate(probabilities):

        if probability > 0:
            last_positive_id = token_id

        cumulative += probability

        if threshold < cumulative:
            return token_id

    # 부동소수점 반올림 오차 대비
    return last_positive_id