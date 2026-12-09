import math

from softmax import softmax
from cross_entropy import cross_entropy

from feed_forward import FeedForwardNetwork
from layer_normalization import residual_add

from transformer_gradients import (
    dense_backward,
    layer_norm_backward,
    ffn_backward
)

from attention_gradients import (
    multi_head_backward
)


def named_parameters(model):

    params = {
        "embedding": model.embedding.weights
    }

    for i, block in enumerate(model.blocks):

        prefix = f"blocks.{i}."

        params[prefix + "wq"] = block.attention.qkv.wq
        params[prefix + "wk"] = block.attention.qkv.wk
        params[prefix + "wv"] = block.attention.qkv.wv
        params[prefix + "wo"] = block.attention.wo

        params[prefix + "norm1.gamma"] = [block.norm1.gamma]
        params[prefix + "norm1.beta"] = [block.norm1.beta]

        params[prefix + "ffn.w1"] = block.ffn.w1
        params[prefix + "ffn.b1"] = [block.ffn.b1]
        params[prefix + "ffn.w2"] = block.ffn.w2
        params[prefix + "ffn.b2"] = [block.ffn.b2]

        params[prefix + "norm2.gamma"] = [block.norm2.gamma]
        params[prefix + "norm2.beta"] = [block.norm2.beta]

    params["lm_head.weights"] = model.lm_head_weights
    params["lm_head.biases"] = [model.lm_head_biases]

    return params


def zero_gradients(params):

    return {
        name: [
            [0.0] * len(row)
            for row in matrix
        ]

        for name, matrix in params.items()
    }


def add_gradients(destination, source):

    for i, row in enumerate(source):

        for j, value in enumerate(row):

            destination[i][j] += value


def loss_and_gradients(model, token_ids, targets):

    if not token_ids or len(token_ids) != len(targets):
        raise ValueError("Invalid training example")

    if len(token_ids) > model.context_size:
        raise ValueError("Context size exceeded")

    if any(
        not 0 <= i < model.vocab_size
        for i in token_ids + targets
    ):
        raise ValueError("Invalid token ID")

    params = named_parameters(model)

    grads = zero_gradients(params)

    count = len(token_ids)

    # =====================================
    # FORWARD PROPAGATION
    # =====================================

    vectors = [
        model.embedding.lookup(token_id)
        for token_id in token_ids
    ]

    vectors = model.position_encoder.forward(vectors)

    caches = []

    for block in model.blocks:

        inputs = vectors

        # Attention
        _, attention = block.attention.forward(
            inputs,
            causal=True
        )

        # Residual + Norm 1
        residual1 = residual_add(
            inputs,
            attention
        )

        normalized1 = block.norm1.forward(
            residual1
        )

        # FFN
        ffn_outputs = block.ffn.forward(
            normalized1
        )

        # Residual + Norm 2
        residual2 = residual_add(
            normalized1,
            ffn_outputs
        )

        vectors = block.norm2.forward(
            residual2
        )

        caches.append((
            inputs,
            residual1,
            normalized1,
            residual2
        ))

    # =====================================
    # LM HEAD + CROSS ENTROPY
    # =====================================

    loss = 0.0
    dy = []

    for vector, target in zip(vectors, targets):

        logits = FeedForwardNetwork.dense(
            vector,
            model.lm_head_weights,
            model.lm_head_biases
        )

        loss += cross_entropy(
            logits,
            target
        )

        # Cross Entropy + Softmax Backward
        dlogits = softmax(logits)

        dlogits[target] -= 1.0

        dlogits = [
            value / count
            for value in dlogits
        ]

        dx, dw, db = dense_backward(
            vector,
            model.lm_head_weights,
            dlogits
        )

        dy.append(dx)

        add_gradients(
            grads["lm_head.weights"],
            dw
        )

        add_gradients(
            grads["lm_head.biases"],
            [db]
        )

    # =====================================
    # TRANSFORMER BLOCK BACKWARD
    # =====================================

    for index in reversed(
        range(len(model.blocks))
    ):

        block = model.blocks[index]

        prefix = f"blocks.{index}."

        (
            inputs,
            residual1,
            normalized1,
            residual2
        ) = caches[index]

        dnormalized1 = []

        # 1. Norm 2 Backward
        # 2. FFN Backward
        # 3. Residual Backward

        for i in range(count):

            dr2, dg, db = layer_norm_backward(
                block.norm2,
                residual2[i],
                dy[i]
            )

            add_gradients(
                grads[prefix + "norm2.gamma"],
                [dg]
            )

            add_gradients(
                grads[prefix + "norm2.beta"],
                [db]
            )

            dffn, ffn_grads = ffn_backward(
                block.ffn,
                normalized1[i],
                dr2
            )

            for name, gradient in ffn_grads.items():

                if name.startswith("b"):
                    gradient = [gradient]

                add_gradients(
                    grads[prefix + "ffn." + name],
                    gradient
                )

            # Residual의 두 경로에서 온 기울기 합산
            dnormalized1.append([
                a + b
                for a, b in zip(dr2, dffn)
            ])

        # 4. Norm 1 Backward

        dresidual1 = []

        for i in range(count):

            dr1, dg, db = layer_norm_backward(
                block.norm1,
                residual1[i],
                dnormalized1[i]
            )

            dresidual1.append(dr1)

            add_gradients(
                grads[prefix + "norm1.gamma"],
                [dg]
            )

            add_gradients(
                grads[prefix + "norm1.beta"],
                [db]
            )

        # 5. Multi-Head Attention Backward

        dattn, attention_grads = multi_head_backward(
            block.attention,
            inputs,
            dresidual1,
            causal=True
        )

        for name, gradient in attention_grads.items():

            add_gradients(
                grads[prefix + name],
                gradient
            )

        # 6. Residual Backward

        dy = residual_add(
            dresidual1,
            dattn
        )

    # =====================================
    # EMBEDDING BACKWARD
    # =====================================

    # Positional Encoding은 고정값이므로
    # 기울기를 Embedding으로 그대로 전달

    for token_id, gradient in zip(token_ids, dy):

        for j, value in enumerate(gradient):

            grads["embedding"][token_id][j] += value

    return loss / count, grads


# =========================================
# ADAM OPTIMIZER
# =========================================

class AdamOptimizer:

    def __init__(
        self,
        model,
        learning_rate=0.003
    ):

        if (
            not math.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            raise ValueError("Invalid learning rate")

        self.params = named_parameters(model)

        self.learning_rate = learning_rate

        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8

        self.m = zero_gradients(self.params)
        self.v = zero_gradients(self.params)

        self.step_count = 0

    def step(self, grads):

        # Gradient Clipping
        norm = math.sqrt(
            sum(
                g * g

                for matrix in grads.values()

                for row in matrix

                for g in row
            )
        )

        if not math.isfinite(norm):
            raise RuntimeError("Non-finite gradient")

        scale = (
            1.0 / norm
            if norm > 1.0
            else 1.0
        )

        self.step_count += 1

        correction1 = (
            1.0 - self.beta1 ** self.step_count
        )

        correction2 = (
            1.0 - self.beta2 ** self.step_count
        )

        for name, matrix in self.params.items():

            for i, row in enumerate(matrix):

                for j in range(len(row)):

                    g = grads[name][i][j] * scale

                    self.m[name][i][j] = (
                        self.beta1 * self.m[name][i][j]
                        + (1.0 - self.beta1) * g
                    )

                    self.v[name][i][j] = (
                        self.beta2 * self.v[name][i][j]
                        + (1.0 - self.beta2) * g * g
                    )

                    m_hat = (
                        self.m[name][i][j] / correction1
                    )

                    v_hat = (
                        self.v[name][i][j] / correction2
                    )

                    row[j] -= (
                        self.learning_rate
                        * m_hat
                        / (
                            math.sqrt(v_hat)
                            + self.epsilon
                        )
                    )

        return norm


def evaluate(model, examples):

    total_loss = 0.0
    total_tokens = 0
    correct = 0

    for inputs, targets in examples:

        logits = model.forward(inputs)

        for row, target in zip(logits, targets):

            total_loss += cross_entropy(
                row,
                target
            )

            predicted = max(
                range(len(row)),
                key=lambda i: row[i]
            )

            correct += predicted == target

            total_tokens += 1

    if total_tokens == 0:
        raise ValueError("Empty evaluation dataset")

    loss = total_loss / total_tokens

    return {
        "loss": loss,
        "perplexity": math.exp(loss),
        "accuracy": correct / total_tokens,
        "tokens": total_tokens
    }