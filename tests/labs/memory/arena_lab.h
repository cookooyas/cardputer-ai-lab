#pragma once

#include <cstddef>

namespace tinyai
{

    void format_arena_report(
        void *buffer,
        std::size_t capacity,
        char *output,
        std::size_t outputSize);

}