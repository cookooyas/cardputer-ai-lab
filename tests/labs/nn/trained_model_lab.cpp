#include "trained_model_lab.h"

#include "memory/memory_arena.h"
#include "nn/dense_layer.h"

#include <cstdio>
#include <cmath>
#include <new>

namespace tinyai
{

    namespace
    {

        constexpr std::size_t MODEL_BYTES =
            4 * sizeof(float);

        constexpr std::size_t LAYER_BYTES =
            2 * sizeof(float);

        struct Workspace
        {

            float input[1];
            float hidden[2];
            float output[1];

            float bias[2];
            float weights[2];
        };

        static_assert(sizeof(float) == 4, "FP32 required");
        static_assert(sizeof(Workspace) == 32, "Invalid workspace");

    }

    // 공통 모델 실행 및 검증
    bool format_trained_model_report(
        ByteReader &reader,
        void *buffer,
        const HardwareProfile &profile,
        char *output,
        std::size_t outputSize)
    {

        // 1. 모델 파일 크기 검증
        if (reader.size() != MODEL_BYTES)
        {

            std::snprintf(
                output, outputSize,
                "Invalid model size\n"
                "Test: FAIL\n");

            return false;
        }

        // 2. Arena 구성
        MemoryArena arena(
            buffer,
            profile.arena_bytes);

        void *workspaceMemory = arena.allocate(
            sizeof(Workspace),
            alignof(Workspace));

        if (!workspaceMemory)
        {

            std::snprintf(
                output, outputSize,
                "Allocation failed\n"
                "Test: FAIL\n");

            return false;
        }

        Workspace *work =
            new (workspaceMemory) Workspace{};

        // 3. 추론 테스트 데이터
        const float inputs[] = {
            1.0f, 2.0f, 3.0f, 4.0f,
            5.0f, 10.0f, 100.0f, -2.0f};

        std::size_t errors = 0;
        std::size_t readCount = 0;
        std::size_t totalRead = 0;

        float result5 = 0.0f;
        float result10 = 0.0f;
        float result100 = 0.0f;
        float resultNegative = 0.0f;

        // 4. 각 입력값에 대해 추론 수행
        for (float x : inputs)
        {

            work->input[0] = x;

            // Layer 1 가중치 읽기
            // Offset 0: W1, W2
            if (!reader.read_at(
                    0,
                    work->weights,
                    LAYER_BYTES))
            {

                std::snprintf(
                    output, outputSize,
                    "Layer 1 read failed\n"
                    "Test: FAIL\n");

                return false;
            }

            readCount++;
            totalRead += LAYER_BYTES;

            // Layer 1: 1 -> 2
            dense_forward(
                work->input,
                work->weights,
                work->bias,
                work->hidden,
                1,
                2,
                Activation::ReLU);

            // Layer 2 가중치 읽기
            // Offset 8: W3, W4
            // 동일한 가중치 버퍼 재사용
            if (!reader.read_at(
                    LAYER_BYTES,
                    work->weights,
                    LAYER_BYTES))
            {

                std::snprintf(
                    output, outputSize,
                    "Layer 2 read failed\n"
                    "Test: FAIL\n");

                return false;
            }

            readCount++;
            totalRead += LAYER_BYTES;

            // Layer 2: 2 -> 1
            dense_forward(
                work->hidden,
                work->weights,
                work->bias,
                work->output,
                2,
                1,
                Activation::Linear);

            float prediction = work->output[0];

            // 5. 예측값 검증
            float expected =
                x > 0.0f ? x * 2.0f : 0.0f;

            float error =
                std::fabs(prediction - expected);

            float tolerance =
                std::fmax(
                    1e-6f,
                    std::fabs(expected) * 1e-6f);

            if (
                !std::isfinite(prediction) || error > tolerance)
            {
                errors++;
            }

            // LCD 및 콘솔 출력용 결과 보관
            if (x == 5.0f)
            {
                result5 = prediction;
            }

            if (x == 10.0f)
            {
                result10 = prediction;
            }

            if (x == 100.0f)
            {
                result100 = prediction;
            }

            if (x == -2.0f)
            {
                resultNegative = prediction;
            }
        }

        // 6. 메모리 및 실행 검증
        MemoryStats stats = arena.stats();

        bool passed =
            errors == 0 && readCount == 16 && totalRead == 128 && stats.used == sizeof(Workspace) && stats.allocations == 1 && stats.failures == 0;

        // 7. 결과 출력
        std::snprintf(
            output,
            outputSize,

            "TRAINED MODEL\n"
            "Model: %u B\n"
            "Arena: %u B\n"
            "Weight: %u B\n"
            "Reads: %u\n"
            "Read: %u B\n"
            "5 -> %.6f\n"
            "10 -> %.6f\n"
            "100 -> %.6f\n"
            "-2 -> %.6f\n"
            "Errors: %u\n"
            "Test: %s\n",

            static_cast<unsigned>(MODEL_BYTES),
            static_cast<unsigned>(stats.used),
            static_cast<unsigned>(LAYER_BYTES),
            static_cast<unsigned>(readCount),
            static_cast<unsigned>(totalRead),

            result5,
            result10,
            result100,
            resultNegative,

            static_cast<unsigned>(errors),

            passed ? "PASS" : "FAIL");

        return passed;
    }

}