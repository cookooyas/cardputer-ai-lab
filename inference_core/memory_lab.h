#pragma once

#include <cstddef>

namespace tinyai
{

    using HeapReader = std::size_t (*)();

    void format_memory_report(
        char *output,
        std::size_t capacity,
        HeapReader read_heap = nullptr);

}