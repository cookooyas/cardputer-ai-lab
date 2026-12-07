#pragma once

#include <cstddef>

namespace tinyai
{

    struct MemoryStats
    {

        std::size_t capacity;
        std::size_t used;
        std::size_t remaining;
        std::size_t peak_used;
        std::size_t allocations;
        std::size_t failures;
        std::size_t padding_bytes;
    };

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

        // 메모리 사용 통계 반환
        MemoryStats stats() const;

    private:
        unsigned char *buffer_;
        std::size_t capacity_;
        std::size_t offset_;

        // 메모리 사용 이력
        std::size_t peak_used_;
        std::size_t allocations_;
        std::size_t failures_;
        std::size_t padding_bytes_;
    };

}