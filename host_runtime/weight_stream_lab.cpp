#include "memory/memory_arena.h"
#include "profiles/hardware_profile.h"
#include "nn/dense_layer.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>

using namespace tinyai;

namespace
{

    constexpr std::size_t WIDTH = 128;
    constexpr std::size_t LAYERS = 8;

    // Layer 하나의 가중치
    struct WeightBlock
    {
        float values[WIDTH * WIDTH];
    };

    // 전체 모델의 가중치
    struct FullWeights
    {
        WeightBlock layers[LAYERS];
    };

    // 공통 실행 공간
    struct Workspace
    {
        float ping[WIDTH];
        float pong[WIDTH];
        float bias[WIDTH];
    };

    static_assert(sizeof(float) == 4, "FP32 required");

    static_assert(
        sizeof(WeightBlock) == 65536,
        "Unexpected weight block size");

    static_assert(
        sizeof(FullWeights) == 524288,
        "Unexpected model size");

    enum class Result
    {
        Pass,
        BudgetExceeded,
        Fail
    };

    Result run(
        void *buffer,
        const HardwareProfile &profile,
        bool streaming)
    {

        const char *mode =
            streaming ? "STREAMING" : "BASELINE";

        MemoryArena arena(
            buffer,
            profile.arena_bytes);

        // 1. 공통 실행 버퍼 확보
        void *workspaceMemory = arena.allocate(
            sizeof(Workspace),
            alignof(Workspace));

        if (!workspaceMemory)
        {
            return Result::Fail;
        }

        Workspace *work = new (workspaceMemory)
            Workspace{};

        // 2. 가중치 공간 확보
        std::size_t weightBytes =
            streaming
                ? sizeof(WeightBlock)
                : sizeof(FullWeights);

        void *weightMemory = arena.allocate(
            weightBytes,
            alignof(WeightBlock));

        if (!weightMemory)
        {

            std::printf(
                "%s: BUDGET EXCEEDED\n"
                "Required: %zu B\n",
                mode,
                sizeof(Workspace) + weightBytes);

            return Result::BudgetExceeded;
        }

        FullWeights *full = nullptr;
        WeightBlock *block = nullptr;

        if (streaming)
        {
            block = new (weightMemory) WeightBlock;
        }
        else
        {
            full = new (weightMemory) FullWeights;
        }

        // 3. 모델 파일 열기
        std::ifstream file(
            "model_artifacts/stream_model.bin",
            std::ios::binary | std::ios::ate);

        if (!file ||
            file.tellg() != std::streampos(
                                sizeof(FullWeights)))
        {

            std::printf("Invalid model file\n");

            return Result::Fail;
        }

        file.seekg(0, std::ios::beg);

        // 4. 기존 방식: 전체 가중치 로딩
        if (!streaming)
        {

            file.read(
                reinterpret_cast<char *>(full),
                sizeof(FullWeights));

            if (!file)
            {
                return Result::Fail;
            }
        }

        // 최초 입력: 0, 1, 2, ..., 127
        for (std::size_t i = 0; i < WIDTH; i++)
        {
            work->ping[i] = static_cast<float>(i);
        }

        float *input = work->ping;
        float *output = work->pong;

        // 5. 추론 실행
        for (std::size_t i = 0; i < LAYERS; i++)
        {

            const float *weights;

            if (streaming)
            {

                // 필요한 Layer만 파일에서 읽기
                std::size_t offset =
                    i * sizeof(WeightBlock);

                file.seekg(offset, std::ios::beg);

                file.read(
                    reinterpret_cast<char *>(block),
                    sizeof(WeightBlock));

                if (!file)
                {
                    return Result::Fail;
                }

                weights = block->values;
            }
            else
            {

                weights = full->layers[i].values;
            }

            // 기존에 구현한 추론 함수 재사용
            dense_forward(
                input,
                weights,
                work->bias,
                output,
                WIDTH,
                WIDTH,
                Activation::Linear);

            // Ping-Pong
            float *temp = input;
            input = output;
            output = temp;
        }

        // 6. 전체 출력값 검증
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

        MemoryStats stats = arena.stats();

        passed =
            passed &&
            stats.used ==
                sizeof(Workspace) + weightBytes &&
            stats.allocations == 2 &&
            stats.failures == 0;

        std::printf(
            "%s\n"
            "Weight RAM: %zu B\n"
            "Arena Used: %zu B\n"
            "Y: %.0f %.0f %.0f ...\n"
            "Test: %s\n",

            mode,
            weightBytes,
            stats.used,

            input[0],
            input[1],
            input[2],

            passed ? "PASS" : "FAIL");

        return passed
                   ? Result::Pass
                   : Result::Fail;
    }

}

int main(int argc, char *argv[])
{

    if (argc != 3 ||
        std::strcmp(argv[1], "--profile") != 0)
    {

        std::printf(
            "Usage: weight_stream_lab "
            "--profile windows|cardputer\n");

        return 1;
    }

    bool windows =
        std::strcmp(argv[2], "windows") == 0;

    bool cardputer =
        std::strcmp(argv[2], "cardputer") == 0;

    if (!windows && !cardputer)
    {
        return 1;
    }

    HardwareProfile profile =
        windows
            ? windows_profile()
            : cardputer_profile();

    void *buffer = std::malloc(
        profile.arena_bytes);

    if (!buffer)
    {
        return 1;
    }

    std::printf(
        "WEIGHT STREAM LAB\n"
        "Profile: %s\n"
        "Capacity: %zu B\n\n",
        profile.name,
        profile.arena_bytes);

    Result baseline = run(
        buffer, profile, false);

    std::printf("\n");

    Result streaming = run(
        buffer, profile, true);

    bool passed =
        streaming == Result::Pass &&
        (windows
             ? baseline == Result::Pass
             : baseline == Result::BudgetExceeded);

    std::printf(
        "\nOverall: %s\n",
        passed ? "PASS" : "FAIL");

    std::free(buffer);

    return passed ? 0 : 1;
}