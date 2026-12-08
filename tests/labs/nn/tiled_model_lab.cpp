#include "tiled_model_lab.h"

#include "memory/memory_arena.h"
#include "memory/memory_planner.h"
#include "nn/dense_layer.h"

#include <cstdio>
#include <new>

namespace tinyai
{

    namespace
    {

        constexpr std::size_t INPUT_SIZE = 512;
        constexpr std::size_t OUTPUT_SIZE = 512;

        constexpr std::size_t MAX_WEIGHT_BUFFER =
            64 * 1024;

        constexpr std::size_t MODEL_BYTES =
            INPUT_SIZE * OUTPUT_SIZE * sizeof(float);

        struct Workspace
        {

            float input[INPUT_SIZE];
            float output[OUTPUT_SIZE];
            float bias[OUTPUT_SIZE];
        };

        static_assert(
            sizeof(float) == 4,
            "FP32 required");

        static_assert(
            sizeof(Workspace) == 6144,
            "Invalid workspace size");

    }

    bool format_tiled_model_report(
        ByteReader &reader,
        void *buffer,
        const HardwareProfile &profile,
        char *output,
        std::size_t outputSize,
        TiledClockMicros now_us)
    {

        if (
            !now_us || reader.size() != MODEL_BYTES)
        {
            std::snprintf(
                output, outputSize,
                "Invalid model or clock\n"
                "Test: FAIL\n");

            return false;
        }

        std::uint32_t totalStart = now_us();
        std::uint32_t readUs = 0;
        std::uint32_t computeUs = 0;

        // 1. 실행 계획 생성
        DenseMemoryPlan plan =
            MemoryPlanner::createPlan(
                INPUT_SIZE,
                OUTPUT_SIZE,
                profile.arena_bytes,
                MAX_WEIGHT_BUFFER);

        // 실행 가능한 계획인지 확인
        if (!plan.executable)
        {

            std::snprintf(
                output, outputSize,
                "MEMORY PLANNER\n"
                "Cap: %u B\n"
                "Plan: REJECTED\n"
                "Insufficient memory\n"
                "Test: FAIL\n",
                static_cast<unsigned>(
                    profile.arena_bytes));

            return false;
        }

        // 2. 실제 Arena 생성
        MemoryArena arena(
            buffer,
            profile.arena_bytes);

        // Planner가 계산한 크기로 메모리 할당
        void *workMemory = arena.allocate(
            plan.workspace_bytes,
            alignof(Workspace));

        void *tileMemory = arena.allocate(
            plan.tile_bytes,
            alignof(float));

        if (!workMemory || !tileMemory)
        {

            std::snprintf(
                output, outputSize,
                "Allocation failed\n"
                "Test: FAIL\n");

            return false;
        }

        Workspace *work =
            new (workMemory) Workspace{};

        float *weights =
            new (tileMemory) float[plan.tile_rows * INPUT_SIZE];

        // 3. 입력값 초기화
        for (std::size_t i = 0; i < INPUT_SIZE; i++)
        {

            work->input[i] =
                (i % 2 == 0) ? 2.0f : 1.0f;
        }

        for (std::size_t i = 0; i < OUTPUT_SIZE; i++)
        {

            work->bias[i] =
                static_cast<float>(i % 5) - 2.0f;
        }

        std::size_t totalRead = 0;
        std::size_t tileCount = 0;

        // 4. 계획에 따른 Tiled Computation
        for (
            std::size_t firstRow = 0;
            firstRow < OUTPUT_SIZE;
            firstRow += plan.tile_rows)
        {

            std::size_t rows =
                OUTPUT_SIZE - firstRow;

            if (rows > plan.tile_rows)
            {
                rows = plan.tile_rows;
            }

            std::size_t offset =
                firstRow * plan.row_bytes;

            std::size_t bytes =
                rows * plan.row_bytes;

            // SD 또는 PC 파일에서 가중치 읽기
            std::uint32_t readStart = now_us();

            bool readOk = reader.read_at(
                offset,
                weights,
                bytes);

            readUs += now_us() - readStart;

            if (!readOk)
            {

                std::snprintf(
                    output, outputSize,
                    "Tile read failed: %u\n"
                    "Test: FAIL\n",
                    static_cast<unsigned>(tileCount + 1));

                return false;
            }

            totalRead += bytes;

            // Dense 연산
            std::uint32_t computeStart = now_us();

            dense_forward(
                work->input,
                weights,
                work->bias + firstRow,
                work->output + firstRow,
                INPUT_SIZE,
                rows,
                Activation::Linear);

            computeUs += now_us() - computeStart;

            tileCount++;
        }

        // 5. 전체 결과 검증
        std::size_t errors = 0;

        for (std::size_t i = 0; i < OUTPUT_SIZE; i++)
        {

            float expected =
                static_cast<float>(256 * (i + 1)) + work->bias[i];

            if (work->output[i] != expected)
            {
                errors++;
            }
        }

        MemoryStats stats = arena.stats();

        bool passed =
            errors == 0 && totalRead == MODEL_BYTES && tileCount == plan.tile_count && stats.used == plan.required_bytes && stats.allocations == 2 && stats.failures == 0;

        std::uint32_t totalUs =
            now_us() - totalStart;

        // 6. 결과 출력
        std::snprintf(
            output,
            outputSize,

            "MEMORY PLANNER\n"
            "Cap: %u B\n"
            "Work: %u B\n"
            "Tile: %u B\n"
            "Rows: %u Tiles: %u\n"
            "Read: %u B\n"
            "Arena: %u B\n"
            "Y: %.0f %.0f %.0f\n"
            "Last: %.0f\n"
            "Errors: %u\n"
            "Read us: %u\n"
            "CPU us: %u\n"
            "Total us: %u\n"
            "Test: %s\n",

            static_cast<unsigned>(
                profile.arena_bytes),

            static_cast<unsigned>(
                plan.workspace_bytes),

            static_cast<unsigned>(
                plan.tile_bytes),

            static_cast<unsigned>(
                plan.tile_rows),

            static_cast<unsigned>(tileCount),
            static_cast<unsigned>(totalRead),
            static_cast<unsigned>(stats.used),

            work->output[0],
            work->output[1],
            work->output[2],
            work->output[OUTPUT_SIZE - 1],

            static_cast<unsigned>(errors),
            static_cast<unsigned>(readUs),
            static_cast<unsigned>(computeUs),
            static_cast<unsigned>(totalUs),

            passed ? "PASS" : "FAIL");

        return passed;
    }

}