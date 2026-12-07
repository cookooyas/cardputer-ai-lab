#include "dense_layer.h"
#include "neuron.h"
#include "math/vector_ops.h"

namespace tinyai
{

    void dense_forward(
        const float *input,
        const float *weights,
        const float *biases,
        float *output,
        std::size_t inputSize,
        std::size_t outputSize,
        Activation activation)
    {

        // 각 뉴런을 순회
        for (std::size_t i = 0; i < outputSize; i++)
        {

            // 현재 뉴런의 가중치 시작 주소
            const float *neuronWeights =
                weights + i * inputSize;

            if (activation == Activation::ReLU)
            {

                output[i] = neuron_forward(
                    input,
                    neuronWeights,
                    inputSize,
                    biases[i]);
            }
            else
            {

                output[i] = dot_product(
                                input,
                                neuronWeights,
                                inputSize) +
                            biases[i];
            }
        }
    }

}