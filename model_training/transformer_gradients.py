import math


def dense_backward(x, weights, dy):

    # 입력 벡터의 기울기
    dx = [0.0] * len(x)

    # 가중치의 기울기
    dw = []

    for row, gradient in zip(weights, dy):

        dw.append([
            gradient * value
            for value in x
        ])

        for j, weight in enumerate(row):

            dx[j] += weight * gradient

    # Bias의 기울기
    db = dy[:]

    return dx, dw, db


def layer_norm_backward(layer, x, dy):

    count = len(x)

    # 순전파에서 사용한 평균과 분산
    mean = sum(x) / count

    variance = sum(
        (value - mean) ** 2
        for value in x
    ) / count

    inv_std = 1.0 / math.sqrt(
        variance + layer.epsilon
    )

    # 정규화된 입력
    normalized = [
        (value - mean) * inv_std
        for value in x
    ]

    # Gamma의 기울기
    dgamma = [
        gradient * value

        for gradient, value in zip(
            dy,
            normalized
        )
    ]

    # Beta의 기울기
    dbeta = dy[:]

    # 정규화 연산의 역전파
    g = [
        gradient * gamma

        for gradient, gamma in zip(
            dy,
            layer.gamma
        )
    ]

    mean_g = sum(g) / count

    mean_gz = sum(
        a * b
        for a, b in zip(g, normalized)
    ) / count

    # 입력 벡터의 기울기
    dx = [
        inv_std * (
            a - mean_g - b * mean_gz
        )

        for a, b in zip(g, normalized)
    ]

    return dx, dgamma, dbeta


def ffn_backward(ffn, x, dy):

    # 순전파 결과 재계산
    hidden, _ = ffn.forward_token(x)

    # 1. Dense Layer 2 역전파
    dh, dw2, db2 = dense_backward(
        hidden,
        ffn.w2,
        dy
    )

    # 2. ReLU 역전파
    dz = [
        gradient if value > 0.0 else 0.0

        for gradient, value in zip(
            dh,
            hidden
        )
    ]

    # 3. Dense Layer 1 역전파
    dx, dw1, db1 = dense_backward(
        x,
        ffn.w1,
        dz
    )

    gradients = {
        "w1": dw1,
        "b1": db1,
        "w2": dw2,
        "b2": db2
    }

    return dx, gradients