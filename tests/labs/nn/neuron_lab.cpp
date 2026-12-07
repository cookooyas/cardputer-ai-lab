#include "neuron_lab.h"

#include "nn/neuron.h"
#include "memory/memory_arena.h"

#include <cstdio>
#include <new>

namespace tinyai
{

    namespace
    {

        struct NeuronBuffers
        {

            float input[3];
            float weights[3];
            float bias[2];
            float output[2];
        };

    }

    bool format_neuron_report(
        void *buffer,
        const HardwareProfile &profile,
        char *output,
        std::size_t outputSize)
    {

        // 1. Memory Arena 생성
        MemoryArena arena(
            buffer,
            profile.arena_bytes);

        // 2. 데이터 공간 확보
        void *memory = arena.allocate(
            sizeof(NeuronBuffers),
            alignof(NeuronBuffers));

        if (!memory)
        {

            std::snprintf(
                output,
                outputSize,
                "Allocation failed\nTest: FAIL\n");

            return false;
        }

        // 3. 데이터 초기화
        NeuronBuffers *data = new (memory)
            NeuronBuffers{

                {2.0f, 3.0f, 4.0f},

                {0.5f, 0.25f, -1.0f},

                {1.25f, 3.25f},

                {}

        };

        // 4. 동일 뉴런에 서로 다른 편향 적용
        for (std::size_t i = 0; i < 2; i++)
        {

            data->output[i] = neuron_forward(
                data->input,
                data->weights,
                3,
                data->bias[i]);
        }

        // 5. Memory Tracker 조회
        MemoryStats stats = arena.stats();

        // 6. 연산 결과 검증
        bool passed =
            data->output[0] == 0.0f &&
            data->output[1] == 1.0f &&
            stats.used == sizeof(NeuronBuffers) &&
            stats.allocations == 1 &&
            stats.failures == 0;

        // 7. 결과 출력
        std::snprintf(
            output,
            outputSize,

            "NEURON LAB\n"
            "Profile: %s\n"
            "Activation: ReLU\n"
            "B1: %.2f Y1: %.2f\n"
            "B2: %.2f Y2: %.2f\n"
            "Used: %u B\n"
            "Peak: %u B\n"
            "Allocations: %u\n"
            "Test: %s\n",

            profile.name,

            data->bias[0],
            data->output[0],

            data->bias[1],
            data->output[1],

            (unsigned)stats.used,
            (unsigned)stats.peak_used,
            (unsigned)stats.allocations,

            passed ? "PASS" : "FAIL");

        return passed;
    }

}