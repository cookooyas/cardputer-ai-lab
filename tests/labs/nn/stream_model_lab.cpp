#include "stream_model_lab.h"

#include "memory/memory_arena.h"
#include "nn/dense_layer.h"

#include <cstdio>
#include <new>

namespace tinyai
{

    namespace
    {

        constexpr std::size_t WIDTH = 128;
        constexpr std::size_t LAYERS = 8;

        struct Workspace
        {

            float ping[WIDTH];
            float pong[WIDTH];
            float bias[WIDTH];
        };

        struct WeightBlock
        {

            float values[WIDTH * WIDTH];
        };

        static_assert(
            sizeof(float) == 4,
            "FP32 required");

        static_assert(
            sizeof(WeightBlock) == 65536,
            "Invalid weight size");

        constexpr std::size_t MODEL_BYTES =
            LAYERS * sizeof(WeightBlock);

    }

    bool format_stream_model_report(
        ByteReader &reader,
        void *buffer,
        const HardwareProfile &profile,
        char *output,
        std::size_t outputSize,
        ClockMicros now_us)
    {

        // ==================================
        // 0. 성능 측정 변수 초기화
        // ==================================

        if (!now_us)
        {

            std::snprintf(
                output,
                outputSize,
                "Invalid clock\n"
                "Test: FAIL\n");

            return false;
        }

        std::uint32_t totalStart = now_us();

        std::uint32_t readUs = 0;
        std::uint32_t computeUs = 0;

        // ==================================
        // 1. 모델 파일 크기 검증
        // ==================================

        if (reader.size() != MODEL_BYTES)
        {

            std::snprintf(
                output,
                outputSize,
                "Invalid model size\n"
                "Test: FAIL\n");

            return false;
        }

        // ==================================
        // 2. Memory Arena 초기화
        // ==================================

        MemoryArena arena(
            buffer,
            profile.arena_bytes);

        void *workspaceMemory = arena.allocate(
            sizeof(Workspace),
            alignof(Workspace));

        void *weightMemory = arena.allocate(
            sizeof(WeightBlock),
            alignof(WeightBlock));

        if (!workspaceMemory || !weightMemory)
        {

            std::snprintf(
                output,
                outputSize,
                "Allocation failed\n"
                "Test: FAIL\n");

            return false;
        }

        Workspace *work = new (workspaceMemory)
            Workspace{};

        WeightBlock *weights = new (weightMemory)
            WeightBlock;

        // ==================================
        // 3. 입력 데이터 초기화
        // ==================================

        for (std::size_t i = 0; i < WIDTH; i++)
        {

            work->ping[i] = static_cast<float>(i);
        }

        float *input = work->ping;
        float *result = work->pong;

        std::size_t totalRead = 0;

        // ==================================
        // 4. Layer별 스트리밍 추론
        // ==================================

        for (std::size_t i = 0; i < LAYERS; i++)
        {

            std::size_t offset =
                i * sizeof(WeightBlock);

            // ------------------------------
            // 4-1. 가중치 읽기 시간 측정
            // ------------------------------

            std::uint32_t readStart = now_us();

            bool readOk = reader.read_at(
                offset,
                weights->values,
                sizeof(WeightBlock));

            readUs += now_us() - readStart;

            if (!readOk)
            {

                std::snprintf(
                    output,
                    outputSize,
                    "Read failed: L%u\n"
                    "Test: FAIL\n",
                    (unsigned)(i + 1));

                return false;
            }

            totalRead += sizeof(WeightBlock);

            // ------------------------------
            // 4-2. CPU 연산 시간 측정
            // ------------------------------

            std::uint32_t computeStart = now_us();

            dense_forward(
                input,
                weights->values,
                work->bias,
                result,
                WIDTH,
                WIDTH,
                Activation::Linear);

            computeUs += now_us() - computeStart;

            // ------------------------------
            // 4-3. Ping-Pong 포인터 교환
            // ------------------------------

            float *temp = input;

            input = result;
            result = temp;
        }

        // ==================================
        // 5. 전체 출력값 검증
        // ==================================

        bool passed = true;

        for (std::size_t i = 0; i < WIDTH; i++)
        {

            float expected = static_cast<float>(
                256 * ((i + 36) % WIDTH));

            if (input[i] != expected)
            {

                passed = false;
            }
        }

        // ==================================
        // 6. 메모리 및 읽기 용량 검증
        // ==================================

        MemoryStats stats = arena.stats();

        passed =
            passed &&
            totalRead == MODEL_BYTES &&
            stats.used ==
                sizeof(Workspace) +
                    sizeof(WeightBlock) &&
            stats.allocations == 2 &&
            stats.failures == 0;

        // ==================================
        // 7. 전체 실행 시간 계산
        // ==================================

        std::uint32_t totalUs =
            now_us() - totalStart;

        std::uint32_t overheadUs =
            totalUs - readUs - computeUs;

        // ==================================
        // 8. 최종 결과 출력
        // ==================================

        std::snprintf(
            output,
            outputSize,

            "STORAGE STREAM LAB\n"
            "Profile: %s\n"
            "Model: %u B\n"
            "Read: %u B\n"
            "Arena: %u B\n"
            "Peak: %u B\n"
            "Allocations: %u\n"
            "Y: %.0f %.0f %.0f\n"
            "Read us: %u\n"
            "CPU us: %u\n"
            "Other us: %u\n"
            "Total us: %u\n"
            "Test: %s\n",

            profile.name,

            (unsigned)MODEL_BYTES,
            (unsigned)totalRead,
            (unsigned)stats.used,
            (unsigned)stats.peak_used,
            (unsigned)stats.allocations,

            input[0],
            input[1],
            input[2],

            (unsigned)readUs,
            (unsigned)computeUs,
            (unsigned)overheadUs,
            (unsigned)totalUs,

            passed ? "PASS" : "FAIL");

        return passed;
    }

}