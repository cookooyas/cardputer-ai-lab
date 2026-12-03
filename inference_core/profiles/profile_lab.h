#pragma once

#include "hardware_profile.h"
#include "../memory/memory_arena.h"
#include <cstdio>

namespace tinyai
{

    inline void format_profile_report(
        void *buffer,
        const HardwareProfile &profile,
        char *output,
        std::size_t outputSize)
    {

        MemoryArena arena(
            buffer,
            profile.arena_bytes);

        // 1. 동일한 메모리 할당 요청
        void *a = arena.allocate(128 * 1024);
        void *b = arena.allocate(192 * 1024);

        // 2. 두 번째 할당의 예상 성공 여부
        bool expectedB =
            profile.arena_bytes >= 320 * 1024;

        // 3. 예상 메모리 사용량
        std::size_t expectedUsed =
            expectedB ? 320 * 1024 : 128 * 1024;

        // 4. 실제 결과와 예상 결과 비교
        bool passed =
            a != nullptr &&
            (b != nullptr) == expectedB &&
            arena.used() == expectedUsed;

        // 5. 결과 출력
        std::snprintf(
            output,
            outputSize,

            "HARDWARE PROFILE LAB\n"
            "Profile : %s\n"
            "Capacity: %u KiB\n"
            "\n"
            "A 128 KiB: %s\n"
            "B 192 KiB: %s\n"
            "\n"
            "Used    : %u KiB\n"
            "Remain  : %u KiB\n"
            "Test    : %s\n",

            profile.name,
            (unsigned)(profile.arena_bytes / 1024),
            a ? "OK" : "FAIL",
            b ? "OK" : "FAIL",
            (unsigned)(arena.used() / 1024),
            (unsigned)(arena.remaining() / 1024),
            passed ? "PASS" : "FAIL");
    }

}