#pragma once

#include "arena_lab.h"
#include "memory/memory_arena.h"

#include <cstdint>
#include <cstdio>

namespace tinyai
{

    void format_arena_report(
        void *buffer,
        std::size_t capacity,
        char *output,
        std::size_t outputSize)
    {

        MemoryArena arena(buffer, capacity);

        // 1. 일반 할당
        void *a = arena.allocate(3);
        std::size_t usedA = arena.used();

        // 2. 정렬이 필요한 할당
        void *b = arena.allocate(4, 4);
        std::size_t usedB = arena.used();

        // 3. 추가 할당
        void *c = arena.allocate(4096, 4);
        std::size_t usedC = arena.used();

        // 4. 정렬 검증
        bool aligned =
            b != nullptr &&
            c != nullptr &&
            reinterpret_cast<std::uintptr_t>(b) % 4 == 0 &&
            reinterpret_cast<std::uintptr_t>(c) % 4 == 0;

        // 5. 용량 초과 검증
        void *failed = arena.allocate(capacity);

        bool overflow =
            failed == nullptr &&
            arena.used() == usedC;

        // 6. 초기화 검증
        arena.reset();

        bool reset =
            arena.used() == 0 &&
            arena.remaining() == capacity;

        // 7. 동일한 공간 재사용 검증
        void *reused = arena.allocate(3);

        bool reuse =
            a != nullptr && reused == a;

        std::snprintf(
            output,
            outputSize,

            "MEMORY ARENA LAB\n"
            "Capacity: %u B\n"
            "A: 3 B    Used: %u\n"
            "B: 4 B    Used: %u\n"
            "C: 4096 B Used: %u\n"
            "Align   : %s\n"
            "Overflow: %s\n"
            "Reset   : %s\n"
            "Reuse   : %s\n",

            (unsigned)capacity,
            (unsigned)usedA,
            (unsigned)usedB,
            (unsigned)usedC,

            aligned ? "PASS" : "FAIL",
            overflow ? "PASS" : "FAIL",
            reset ? "PASS" : "FAIL",
            reuse ? "PASS" : "FAIL");
    }

}