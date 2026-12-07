#include "vector_ops.h"

namespace tinyai
{

    float dot_product(
        const float *x,
        const float *w,
        std::size_t count)
    {

        float result = 0.0f;

        for (std::size_t i = 0; i < count; i++)
        {

            result += x[i] * w[i];
        }

        return result;
    }

}