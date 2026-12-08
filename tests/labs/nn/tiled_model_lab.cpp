#include "tiled_model_lab.h"

#include "memory/memory_arena.h"
#include "nn/dense_layer.h"

#include <cstdio>
#include <new>

namespace tinyai
{

    namespace
    {

        constexpr std::size_t INPUT_SIZE = 512;
        constexpr std::size_t OUTPUT_SIZE = 512;
        constexpr std::size_t TILE_ROWS = 32;

        constexpr std::size_t MODEL_BYTES =
            INPUT_SIZE * OUTPUT_SIZE * sizeof(float);

        struct Workspace
        {
            float input[INPUT_SIZE];
            float output[OUTPUT_SIZE];
            float bias[OUTPUT_SIZE];
        };

        struct WeightTile
        {
            float values[TILE_ROWS * INPUT_SIZE];
        };

        static_assert(sizeof(float) == 4,
                      "FP32 required");

        static_assert(sizeof(WeightTile) == 65536,
                      "Invalid tile size");

    }

    bool format_tiled_model_report(
        ByteReader &reader,
        void *buffer,
        const HardwareProfile &profile,
        char *output,
        std::size_t outputSize,
        TiledClockMicros now_us)
    {

        if (!now_us || reader.size() != MODEL_BYTES)
        {
            std::snprintf(
                output, outputSize,
                "Invalid model or clock\nTest: FAIL\n");
            return false;
        }

        std::uint32_t totalStart = now_us();
        std::uint32_t readUs = 0;
        std::uint32_t computeUs = 0;

        MemoryArena arena(
            buffer,
            profile.arena_bytes);

        void *workMemory = arena.allocate(
            sizeof(Workspace),
            alignof(Workspace));

        void *tileMemory = arena.allocate(
            sizeof(WeightTile),
            alignof(WeightTile));

        if (!workMemory || !tileMemory)
        {
            std::snprintf(
                output, outputSize,
                "Allocation failed\nTest: FAIL\n");
            return false;
        }

        Workspace *work =
            new (workMemory) Workspace{};

        WeightTile *tile =
            new (tileMemory) WeightTile;

        // 입력 및 bias 초기화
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

        // 행렬을 Tile 단위로 분할하여 연산
        for (
            std::size_t firstRow = 0;
            firstRow < OUTPUT_SIZE;
            firstRow += TILE_ROWS)
        {

            std::size_t rows = OUTPUT_SIZE - firstRow;

            if (rows > TILE_ROWS)
            {
                rows = TILE_ROWS;
            }

            std::size_t offset =
                firstRow * INPUT_SIZE * sizeof(float);

            std::size_t bytes =
                rows * INPUT_SIZE * sizeof(float);

            // 1. SD에서 현재 Tile 읽기
            std::uint32_t readStart = now_us();

            bool readOk = reader.read_at(
                offset,
                tile->values,
                bytes);

            readUs += now_us() - readStart;

            if (!readOk)
            {
                std::snprintf(
                    output, outputSize,
                    "Tile read failed: %u\nTest: FAIL\n",
                    static_cast<unsigned>(tileCount + 1));
                return false;
            }

            totalRead += bytes;

            // 2. 현재 Tile에 해당하는 출력 연산
            std::uint32_t computeStart = now_us();

            dense_forward(
                work->input,
                tile->values,
                work->bias + firstRow,
                work->output + firstRow,
                INPUT_SIZE,
                rows,
                Activation::Linear);

            computeUs += now_us() - computeStart;

            tileCount++;
        }

        // 3. 전체 출력값 검증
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
            errors == 0 && totalRead == MODEL_BYTES && tileCount == (OUTPUT_SIZE + TILE_ROWS - 1) / TILE_ROWS && stats.used == sizeof(Workspace) + sizeof(WeightTile) && stats.allocations == 2 && stats.failures == 0;

        std::uint32_t totalUs = now_us() - totalStart;

        std::snprintf(
            output,
            outputSize,
            "TILED COMPUTATION\n"
            "Model: %u B\n"
            "Tile: %u B\n"
            "Tiles: %u\n"
            "Read: %u B\n"
            "Arena: %u B\n"
            "Y: %.0f %.0f %.0f\n"
            "Last: %.0f\n"
            "Errors: %u\n"
            "Read us: %u\n"
            "CPU us: %u\n"
            "Total us: %u\n"
            "Test: %s\n",

            static_cast<unsigned>(MODEL_BYTES),
            static_cast<unsigned>(sizeof(WeightTile)),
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