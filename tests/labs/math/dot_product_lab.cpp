#include "dot_product_lab.h"
#include "math/vector_ops.h"
#include "memory/memory_arena.h"

#include <cstdio>
#include <new>

namespace tinyai
{

    namespace
    {

        struct Vector3
        {
            float values[3];
        };

    }

    bool format_dot_product_report(
        void *buffer,
        const HardwareProfile &profile,
        char *output,
        std::size_t outputSize)
    {

        // 1. Memory Arena 생성
        MemoryArena arena(
            buffer,
            profile.arena_bytes);

        // 2. 입력 벡터 메모리 확보
        void *xMemory = arena.allocate(
            sizeof(Vector3),
            alignof(Vector3));

        // 3. 가중치 벡터 메모리 확보
        void *wMemory = arena.allocate(
            sizeof(Vector3),
            alignof(Vector3));

        // 4. 할당 실패 검증
        if (!xMemory || !wMemory)
        {

            std::snprintf(
                output,
                outputSize,
                "Allocation failed\nTest: FAIL\n");

            return false;
        }

        // 5. 확보된 메모리에 데이터 생성
        Vector3 *x = new (xMemory)
            Vector3{{2.0f, 3.0f, 4.0f}};

        Vector3 *w = new (wMemory)
            Vector3{{0.5f, 0.25f, -1.0f}};

        // 6. 내적 연산
        float result = dot_product(
            x->values,
            w->values,
            3);

        // 7. Memory Tracker 조회
        MemoryStats stats = arena.stats();

        // 8. 결과 검증
        bool passed =
            result == -2.25f &&
            stats.used == 2 * sizeof(Vector3) &&
            stats.allocations == 2 &&
            stats.failures == 0;

        // 9. 결과 출력
        std::snprintf(
            output,
            outputSize,

            "DOT PRODUCT LAB\n"
            "Profile: %s\n"
            "X: 2.0, 3.0, 4.0\n"
            "W: 0.5, 0.25, -1.0\n"
            "Result: %.2f\n"
            "\n"
            "Used: %u B\n"
            "Peak: %u B\n"
            "Allocations: %u\n"
            "Test: %s\n",

            profile.name,
            result,
            (unsigned)stats.used,
            (unsigned)stats.peak_used,
            (unsigned)stats.allocations,
            passed ? "PASS" : "FAIL");

        return passed;
    }

}