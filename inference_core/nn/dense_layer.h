#pragma once

#include <cstddef>

namespace tinyai
{

    enum class Activation
    {
        Linear,
        ReLU
    };

    void dense_forward(
        const float *input,
        const float *weights,
        const float *biases,
        float *output,
        std::size_t inputSize,
        std::size_t outputSize,
        Activation activation);

}