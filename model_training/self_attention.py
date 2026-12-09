import math

from softmax import softmax


def scaled_dot_product_attention(
    queries,
    keys,
    values,
    causal=False
):

    if not queries or not keys or not values:
        raise ValueError("Empty QKV input")

    if len(queries) != len(keys) or len(keys) != len(values):
        raise ValueError("Invalid token count")

    dimension = len(queries[0])

    if dimension == 0:
        raise ValueError("Invalid dimension")

    for matrix in (queries, keys, values):

        for vector in matrix:

            if len(vector) != dimension:
                raise ValueError("Invalid vector dimension")

    scale = math.sqrt(dimension)

    scores = []
    attention_weights = []
    outputs = []

    for query_index, query in enumerate(queries):

        row_scores = []

        for key_index, key in enumerate(keys):

            # Causal Mask
            if causal and key_index > query_index:

                row_scores.append(float("-inf"))

                continue

            # Query와 Key의 내적
            score = sum(
                q * k
                for q, k in zip(query, key)
            )

            row_scores.append(score / scale)

        scores.append(row_scores)

        # Softmax
        weights = softmax(row_scores)

        attention_weights.append(weights)

        # Value 가중합
        output = [0.0] * dimension

        for weight, value in zip(weights, values):

            for i in range(dimension):

                output[i] += weight * value[i]

        outputs.append(output)

    return scores, attention_weights, outputs