#include "ping_pong_lab.h"

#include "memory/memory_arena.h"
#include "nn/dense_layer.h"

#include <cstdio>
#include <new>

namespace tinyai
{

    namespace
    {

        // 공통 모델 파라미터
        struct Model
        {

            float weights[9];
            float biases[3];
        };

        // 실험용 고정 가중치
        constexpr Model MODEL = {
            {1.0f, 1.0f, 0.0f,
             0.0f, 1.0f, 1.0f,
             1.0f, 0.0f, 1.0f},
            {}};

        // 기존 방식: 모든 결과 저장
        struct BaselineBuffers
        {

            Model model;
            float values[5][3];
        };

        // 개선 방식: 두 배열만 사용
        struct PingPongBuffers
        {

            Model model;
            float values[2][3];
        };

    }

    bool format_ping_pong_report(
        void *buffer,
        const HardwareProfile &profile,
        char *output,
        std::size_t outputSize)
    {

        float reference[3] = {};

        std::size_t baselineUsed = 0;

        bool baselinePassed = false;

        // ==================================
        // 1. 기존 방식 실행
        // ==================================
        {

            MemoryArena arena(
                buffer,
                profile.arena_bytes);

            void *memory = arena.allocate(
                sizeof(BaselineBuffers),
                alignof(BaselineBuffers));

            if (!memory)
            {

                std::snprintf(
                    output,
                    outputSize,
                    "Baseline allocation failed\n"
                    "Test: FAIL\n");

                return false;
            }

            BaselineBuffers *data = new (memory)
                BaselineBuffers{
                    MODEL,
                    {{1.0f, 2.0f, 3.0f}}};

            // 네 계층 실행
            for (std::size_t i = 0; i < 4; i++)
            {

                dense_forward(
                    data->values[i],
                    data->model.weights,
                    data->model.biases,
                    data->values[i + 1],
                    3,
                    3,
                    Activation::ReLU);
            }

            // 최종 결과를 검증용 배열에 보관
            for (std::size_t i = 0; i < 3; i++)
            {

                reference[i] = data->values[4][i];
            }

            MemoryStats stats = arena.stats();

            baselineUsed = stats.used;

            baselinePassed =
                reference[0] == 33.0f &&
                reference[1] == 31.0f &&
                reference[2] == 32.0f &&
                stats.used == sizeof(BaselineBuffers) &&
                stats.peak_used == stats.used &&
                stats.allocations == 1 &&
                stats.failures == 0;
        }

        // ==================================
        // 2. Ping-Pong 방식 실행
        // ==================================

        MemoryArena arena(
            buffer,
            profile.arena_bytes);

        void *memory = arena.allocate(
            sizeof(PingPongBuffers),
            alignof(PingPongBuffers));

        if (!memory)
        {

            std::snprintf(
                output,
                outputSize,
                "Ping-Pong allocation failed\n"
                "Test: FAIL\n");

            return false;
        }

        PingPongBuffers *data = new (memory)
            PingPongBuffers{
                MODEL,
                {{1.0f, 2.0f, 3.0f}}};

        // 두 배열의 시작 주소
        float *input = data->values[0];
        float *result = data->values[1];

        // 네 계층 실행
        for (std::size_t i = 0; i < 4; i++)
        {

            dense_forward(
                input,
                data->model.weights,
                data->model.biases,
                result,
                3,
                3,
                Activation::ReLU);

            // 포인터 교환
            float *temp = input;
            input = result;
            result = temp;
        }

        MemoryStats stats = arena.stats();

        // ==================================
        // 3. 두 방식의 결과 비교
        // ==================================

        bool sameResult =
            input[0] == reference[0] &&
            input[1] == reference[1] &&
            input[2] == reference[2];

        bool passed =
            baselinePassed &&
            sameResult &&
            stats.used == sizeof(PingPongBuffers) &&
            stats.peak_used == stats.used &&
            stats.allocations == 1 &&
            stats.failures == 0 &&
            baselineUsed > stats.used;

        std::snprintf(
            output,
            outputSize,

            "PING PONG LAB\n"
            "Profile: %s\n"
            "Layers: 4\n"
            "Baseline: %u B\n"
            "PingPong: %u B\n"
            "Saved: %u B\n"
            "Y: %.0f %.0f %.0f\n"
            "Same: %s\n"
            "Test: %s\n",

            profile.name,

            (unsigned)baselineUsed,
            (unsigned)stats.used,

            (unsigned)(baselineUsed > stats.used
                           ? baselineUsed - stats.used
                           : 0),

            input[0],
            input[1],
            input[2],

            sameResult ? "YES" : "NO",
            passed ? "PASS" : "FAIL");

        return passed;
    }

}