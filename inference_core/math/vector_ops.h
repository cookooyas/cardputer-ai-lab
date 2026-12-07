#pragma once

#include <cstddef>

namespace tinyai
{

    float dot_product(
        const float *x,
        const float *w,
        std::size_t count);

}