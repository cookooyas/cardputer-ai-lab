#pragma once

#include <cstddef>

namespace tinyai
{

    float neuron_forward(
        const float *input,
        const float *weights,
        std::size_t count,
        float bias);

}