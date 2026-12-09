from softmax import softmax
from cross_entropy import cross_entropy


class BigramModel:

    def __init__(self, vocab_size):

        if vocab_size <= 0:
            raise ValueError("Invalid vocabulary size")

        self.vocab_size = vocab_size

        # V x V 가중치 행렬
        self.weights = [
            [0.0] * vocab_size
            for _ in range(vocab_size)
        ]

    def forward(self, input_id):

        return self.weights[input_id][:]

    def predict(self, input_id):

        logits = self.forward(input_id)

        return softmax(logits)

    def evaluate(self, examples):

        total_loss = 0.0

        for input_id, target_id in examples:

            logits = self.forward(input_id)

            loss = cross_entropy(
                logits,
                target_id
            )

            total_loss += loss

        return total_loss / len(examples)

    def train_epoch(self, examples, learning_rate):

        # Gradient 행렬 초기화
        gradients = [
            [0.0] * self.vocab_size
            for _ in range(self.vocab_size)
        ]

        # 모든 학습 데이터에 대한 Gradient 계산
        for input_id, target_id in examples:

            probabilities = self.predict(input_id)

            for i in range(self.vocab_size):

                target = 1.0 if i == target_id else 0.0

                gradient = probabilities[i] - target

                gradients[input_id][i] += gradient

        # 평균 Gradient를 이용해 가중치 갱신
        count = len(examples)

        for row in range(self.vocab_size):

            for col in range(self.vocab_size):

                gradient = gradients[row][col] / count

                self.weights[row][col] -= (
                    learning_rate * gradient
                )

        return self.evaluate(examples)