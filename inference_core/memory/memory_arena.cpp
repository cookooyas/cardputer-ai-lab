#include "memory_arena.h"
#include <cstdint>

namespace tinyai
{

    MemoryArena::MemoryArena(
        void *buffer,
        std::size_t capacity)
        : buffer_(static_cast<unsigned char *>(buffer)),
          capacity_(buffer ? capacity : 0),
          offset_(0)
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

            return nullptr;
        }

        // 2. 현재 메모리 주소 계산
        const std::uintptr_t address =
            reinterpret_cast<std::uintptr_t>(
                buffer_ + offset_);

        // 3. 정렬에 필요한 Padding 계산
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

            return nullptr;
        }

        // 5. 할당 시작 위치 결정
        const std::size_t start =
            offset_ + padding;

        // 6. 다음 할당 위치로 이동
        offset_ = start + bytes;

        // 7. 확보한 메모리 주소 반환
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

}