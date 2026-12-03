#pragma once

#include <cstddef>

namespace tinyai
{

    class MemoryArena
    {

    public:
        MemoryArena(void *buffer, std::size_t capacity);

        MemoryArena(const MemoryArena &) = delete;
        MemoryArena &operator=(const MemoryArena &) = delete;

        void *allocate(
            std::size_t bytes,
            std::size_t alignment = 1);

        void reset();

        std::size_t used() const;
        std::size_t remaining() const;

    private:
        unsigned char *buffer_;
        std::size_t capacity_;
        std::size_t offset_;
    };

}