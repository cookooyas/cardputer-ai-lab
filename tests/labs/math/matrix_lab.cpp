#include "matrix_lab.h"
#include "math/matrix_ops.h"
#include "memory/memory_arena.h"

#include <cstdio>
#include <new>

namespace tinyai
{

    namespace
    {

        struct MatrixBuffers
        {

            float a[6];
            float b[6];
            float c[4];
            float scratch[3];
        };

    }

    bool format_matrix_report(
        void *buffer,
        const HardwareProfile &profile,
        char *output,
        std::size_t outputSize)
    {

        // 1. Memory Arena 생성
        MemoryArena arena(
            buffer,
            profile.arena_bytes);

        // 2. 행렬 및 임시 버퍼 공간 확보
        void *memory = arena.allocate(
            sizeof(MatrixBuffers),
            alignof(MatrixBuffers));

        if (!memory)
        {

            std::snprintf(
                output,
                outputSize,
                "Allocation failed\nTest: FAIL\n");

            return false;
        }

        // 3. Placement New를 통한 객체 생성
        MatrixBuffers *data = new (memory)
            MatrixBuffers{

                // A: 2 x 3
                {1, 2, 3, 4, 5, 6},

                // B: 3 x 2
                {7, 8, 9, 10, 11, 12},

                // C: 2 x 2
                {},

                // Scratch: 3
                {}

        };

        // 4. 행렬 곱셈 수행
        matrix_multiply(
            data->a,
            data->b,
            data->c,
            2,
            3,
            2,
            data->scratch);

        // 5. 메모리 사용량 확인
        MemoryStats stats = arena.stats();

        // 6. 연산 결과 검증
        bool passed =
            data->c[0] == 58.0f &&
            data->c[1] == 64.0f &&
            data->c[2] == 139.0f &&
            data->c[3] == 154.0f &&
            stats.used == sizeof(MatrixBuffers) &&
            stats.allocations == 1 &&
            stats.failures == 0;

        // 7. 결과 출력
        std::snprintf(
            output,
            outputSize,

            "MATRIX LAB\n"
            "Profile: %s\n"
            "A(2x3) * B(3x2)\n"
            "C: %.0f %.0f\n"
            "   %.0f %.0f\n"
            "Used: %u B\n"
            "Peak: %u B\n"
            "Allocations: %u\n"
            "Test: %s\n",

            profile.name,

            data->c[0],
            data->c[1],
            data->c[2],
            data->c[3],

            (unsigned)stats.used,
            (unsigned)stats.peak_used,
            (unsigned)stats.allocations,

            passed ? "PASS" : "FAIL");

        return passed;
    }

}