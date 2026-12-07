#include "memory_arena.h"
#include <cstdint>

namespace tinyai
{

    MemoryArena::MemoryArena(
        void *buffer,
        std::size_t capacity)
        : buffer_(static_cast<unsigned char *>(buffer)),
          capacity_(buffer ? capacity : 0),
          offset_(0),
          peak_used_(0),
          allocations_(0),
          failures_(0),
          padding_bytes_(0)
    {
    }

    void *MemoryArena::allocate(
        std::size_t bytes,
        std::size_t alignment)
    {

        // 1. 잘못된 요청 검증
        if (!buffer_ ||
            bytes == 0 ||
            alignment == 0 ||
            (alignment & (alignment - 1)) != 0)
        {

            ++failures_;
            return nullptr;
        }

        // 2. 현재 메모리 주소 계산
        const std::uintptr_t address =
            reinterpret_cast<std::uintptr_t>(
                buffer_ + offset_);

        // 3. 정렬 비용 계산
        const std::size_t remainder =
            address % alignment;

        const std::size_t padding =
            remainder == 0
                ? 0
                : alignment - remainder;

        // 4. 메모리 용량 검증
        if (padding > remaining() ||
            bytes > remaining() - padding)
        {

            ++failures_;
            return nullptr;
        }

        // 5. 할당 위치 결정
        const std::size_t start =
            offset_ + padding;

        offset_ = start + bytes;

        // 6. 메모리 사용 이력 기록
        ++allocations_;

        padding_bytes_ += padding;

        if (offset_ > peak_used_)
        {
            peak_used_ = offset_;
        }

        return buffer_ + start;
    }

    void MemoryArena::reset()
    {

        offset_ = 0;
    }

    std::size_t MemoryArena::used() const
    {

        return offset_;
    }

    std::size_t MemoryArena::remaining() const
    {

        return capacity_ - offset_;
    }

    MemoryStats MemoryArena::stats() const
    {

        return {
            capacity_,
            used(),
            remaining(),
            peak_used_,
            allocations_,
            failures_,
            padding_bytes_};
    }

}