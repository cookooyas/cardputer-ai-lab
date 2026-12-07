#pragma once

#include <cstddef>

namespace tinyai
{

    void matrix_multiply(
        const float *a,
        const float *b,
        float *c,
        std::size_t m,
        std::size_t k,
        std::size_t n,
        float *scratch);

}