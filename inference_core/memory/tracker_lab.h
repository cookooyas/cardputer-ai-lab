#pragma once

#include "memory_arena.h"
#include "../profiles/hardware_profile.h"
#include <cstdint>
#include <cstdio>

namespace tinyai
{

    inline bool format_tracker_report(
        void *buffer,
        const HardwareProfile &profile,
        char *output,
        std::size_t outputSize)
    {

        const std::size_t capacity =
            profile.arena_bytes;

        MemoryArena arena(buffer, capacity);

        // 1. 정상 할당
        void *a = arena.allocate(3);
        void *b = arena.allocate(4, 4);
        void *c = arena.allocate(4096, 4);

        // 2. 잘못된 요청 및 용량 초과 검증
        bool invalidBytes =
            arena.allocate(0) == nullptr;

        bool invalidAlign =
            arena.allocate(4, 3) == nullptr;

        bool oversized =
            arena.allocate(capacity) == nullptr;

        MemoryStats before = arena.stats();

        bool first =
            a && b && c &&
            reinterpret_cast<std::uintptr_t>(b) % 4 == 0 &&
            reinterpret_cast<std::uintptr_t>(c) % 4 == 0 &&
            invalidBytes &&
            invalidAlign &&
            oversized &&
            before.used == 4104 &&
            before.peak_used == 4104 &&
            before.allocations == 3 &&
            before.failures == 3 &&
            before.padding_bytes == 1;

        // 3. Reset 및 이력 유지 검증
        arena.reset();

        MemoryStats cleared = arena.stats();

        void *reused = arena.allocate(16);

        MemoryStats after = arena.stats();

        bool resetOk =
            cleared.used == 0 &&
            cleared.remaining == capacity &&
            cleared.peak_used == before.peak_used &&
            cleared.allocations == before.allocations &&
            cleared.failures == before.failures &&
            cleared.padding_bytes == before.padding_bytes &&
            reused &&
            reused == a &&
            after.used == 16 &&
            after.peak_used == 4104 &&
            after.allocations == 4 &&
            after.failures == 3 &&
            after.padding_bytes == 1;

        // 4. 메모리 경계값 검증
        void *exact =
            arena.allocate(arena.remaining());

        bool extra =
            arena.allocate(1) == nullptr;

        MemoryStats full = arena.stats();

        bool boundary =
            exact &&
            extra &&
            full.used == capacity &&
            full.remaining == 0 &&
            full.peak_used == capacity &&
            full.allocations == 5 &&
            full.failures == 4 &&
            full.padding_bytes == 1;

        // 5. 최종 테스트 결과
        bool passed =
            first && resetOk && boundary;

        std::snprintf(
            output,
            outputSize,

            "TRACKER LAB: %s\n"
            "Capacity: %u KiB\n"
            "Used: %u -> %u B\n"
            "Peak: %u -> %u B\n"
            "Alloc: %u Fail: %u\n"
            "Padding: %u B\n"
            "Boundary: %s\n"
            "Test: %s\n",

            profile.name,
            (unsigned)(capacity / 1024),
            (unsigned)before.used,
            (unsigned)after.used,
            (unsigned)before.peak_used,
            (unsigned)after.peak_used,
            (unsigned)after.allocations,
            (unsigned)after.failures,
            (unsigned)after.padding_bytes,

            boundary ? "PASS" : "FAIL",
            passed ? "PASS" : "FAIL");

        return passed;
    }

}