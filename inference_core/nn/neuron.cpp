#include "neuron.h"

#include "math/vector_ops.h"
#include "math/activation_ops.h"

namespace tinyai
{

    float neuron_forward(
        const float *input,
        const float *weights,
        std::size_t count,
        float bias)
    {

        // 1. 가중합 계산
        float z = dot_product(
            input,
            weights,
            count);

        // 2. 편향 적용
        z += bias;

        // 3. 활성화 함수 적용
        return relu(z);
    }

}