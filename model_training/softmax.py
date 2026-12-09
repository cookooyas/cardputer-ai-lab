import math


def softmax(logits):

    if not logits:
        raise ValueError("Logits are empty")

    # 수치적 안정성을 위한 최댓값 계산
    max_logit = max(logits)

    # 지수 함수 적용
    exp_values = [
        math.exp(value - max_logit)
        for value in logits
    ]

    # 지수 함수 결과의 총합
    total = sum(exp_values)

    # 확률 분포로 변환
    probabilities = [
        value / total
        for value in exp_values
    ]

    return probabilities