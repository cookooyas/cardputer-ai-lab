import math

from self_attention import scaled_dot_product_attention
from transformer_gradients import dense_backward


def zeros(rows, cols):

    return [
        [0.0] * cols
        for _ in range(rows)
    ]


def attention_backward(
    queries,
    keys,
    values,
    weights,
    dy,
    causal=True
):

    n = len(queries)
    d = len(queries[0])

    scale = math.sqrt(d)

    dq = zeros(n, d)
    dk = zeros(n, d)
    dv = zeros(n, d)

    for i in range(n):

        end = i + 1 if causal else n

        da = [0.0] * end

        # 1. Value 가중합 역전파
        for j in range(end):

            da[j] = sum(
                dy[i][k] * values[j][k]
                for k in range(d)
            )

            for k in range(d):

                dv[j][k] += (
                    weights[i][j] * dy[i][k]
                )

        # 2. Softmax 역전파
        mean = sum(
            weights[i][j] * da[j]
            for j in range(end)
        )

        for j in range(end):

            ds = (
                weights[i][j]
                * (da[j] - mean)
                / scale
            )

            # 3. Query, Key 역전파
            for k in range(d):

                dq[i][k] += (
                    ds * keys[j][k]
                )

                dk[j][k] += (
                    ds * queries[i][k]
                )

    return dq, dk, dv


def projection_backward(inputs, weights, dy):

    dx = []

    dw = zeros(
        len(weights),
        len(weights[0])
    )

    for x, gradient in zip(inputs, dy):

        token_dx, token_dw, _ = dense_backward(
            x,
            weights,
            gradient
        )

        dx.append(token_dx)

        # 전체 토큰의 가중치 기울기 누적
        for i, row in enumerate(token_dw):

            for j, value in enumerate(row):

                dw[i][j] += value

    return dx, dw


def multi_head_backward(
    layer,
    inputs,
    dy,
    causal=True
):

    # 1. 순전파 결과 재계산
    queries, keys, values = layer.qkv.forward(
        inputs
    )

    n = len(inputs)
    d = layer.embedding_dim

    combined = [
        []
        for _ in inputs
    ]

    cache = []

    for head in range(layer.num_heads):

        start = head * layer.head_dim
        end = start + layer.head_dim

        q = [
            v[start:end]
            for v in queries
        ]

        k = [
            v[start:end]
            for v in keys
        ]

        v = [
            row[start:end]
            for row in values
        ]

        _, weights, outputs = (
            scaled_dot_product_attention(
                q,
                k,
                v,
                causal=causal
            )
        )

        cache.append(
            (q, k, v, weights)
        )

        for i in range(n):

            combined[i].extend(outputs[i])

    # 2. Output Projection 역전파
    dc, dwo = projection_backward(
        combined,
        layer.wo,
        dy
    )

    dq = zeros(n, d)
    dk = zeros(n, d)
    dv = zeros(n, d)

    # 3. Head별 Attention 역전파
    for head, (q, k, v, weights) in enumerate(cache):

        start = head * layer.head_dim
        end = start + layer.head_dim

        dh = [
            row[start:end]
            for row in dc
        ]

        hq, hk, hv = attention_backward(
            q,
            k,
            v,
            weights,
            dh,
            causal=causal
        )

        for i in range(n):

            dq[i][start:end] = hq[i]
            dk[i][start:end] = hk[i]
            dv[i][start:end] = hv[i]

    # 4. QKV Projection 역전파
    dxq, dwq = projection_backward(
        inputs,
        layer.qkv.wq,
        dq
    )

    dxk, dwk = projection_backward(
        inputs,
        layer.qkv.wk,
        dk
    )

    dxv, dwv = projection_backward(
        inputs,
        layer.qkv.wv,
        dv
    )

    # 5. 입력 벡터의 전체 기울기
    dx = [
        [
            dxq[i][j]
            + dxk[i][j]
            + dxv[i][j]

            for j in range(d)
        ]

        for i in range(n)
    ]

    gradients = {
        "wq": dwq,
        "wk": dwk,
        "wv": dwv,
        "wo": dwo
    }

    return dx, gradients