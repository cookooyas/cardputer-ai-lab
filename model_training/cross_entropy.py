import math


def cross_entropy(logits, target_id):

    if not logits:
        raise ValueError("Logits are empty")

    if not 0 <= target_id < len(logits):
        raise ValueError("Invalid target ID")

    # Logits의 최댓값
    max_logit = max(logits)

    # 수치적으로 안정적인 지수 함수 계산
    exp_sum = sum(
        math.exp(value - max_logit)
        for value in logits
    )

    # 정답 토큰에 대한 Cross Entropy
    loss = (
        math.log(exp_sum)
        + (max_logit - logits[target_id])
    )

    return loss