#include "network_lab.h"
#include "nn/dense_layer.h"
#include "memory/memory_arena.h"

#include <cstdio>
#include <new>

namespace tinyai
{

    namespace
    {

        struct NetworkBuffers
        {

            float input[3];

            // Layer 1
            float w1[12];
            float b1[4];
            float hidden[4];

            // Layer 2
            float w2[8];
            float b2[2];
            float output[2];
        };

    }

    bool format_network_report(
        void *buffer,
        const HardwareProfile &profile,
        char *output,
        std::size_t outputSize)
    {

        MemoryArena arena(
            buffer,
            profile.arena_bytes);

        void *memory = arena.allocate(
            sizeof(NetworkBuffers),
            alignof(NetworkBuffers));

        if (!memory)
        {

            std::snprintf(
                output,
                outputSize,
                "Allocation failed\nTest: FAIL\n");

            return false;
        }

        // Arena 내부 데이터 초기화
        NetworkBuffers *data = new (memory)
            NetworkBuffers{

                // Input
                {2.0f, 3.0f, 4.0f},

                // Layer 1 Weights
                {
                    0.5f, 0.25f, -1.0f,
                    1.0f, 0.0f, 0.0f,
                    0.0f, 1.0f, 1.0f,
                    -1.0f, 1.0f, 0.0f},

                // Layer 1 Biases
                {1.25f, 0.0f, -1.0f, 0.0f},

                // Hidden Output
                {},

                // Layer 2 Weights
                {
                    1.0f, 0.5f, -0.5f, 1.0f,
                    -1.0f, 1.0f, 0.5f, -2.0f},

                // Layer 2 Biases
                {0.5f, -1.0f},

                // Final Output
                {}

        };

        // Layer 1: 3 -> 4
        dense_forward(
            data->input,
            data->w1,
            data->b1,
            data->hidden,
            3,
            4,
            Activation::ReLU);

        // Layer 2: 4 -> 2
        dense_forward(
            data->hidden,
            data->w2,
            data->b2,
            data->output,
            4,
            2,
            Activation::Linear);

        // Validation
        MemoryStats stats = arena.stats();

        bool passed =
            data->hidden[0] == 0.0f &&
            data->hidden[1] == 2.0f &&
            data->hidden[2] == 6.0f &&
            data->hidden[3] == 1.0f &&
            data->output[0] == -0.5f &&
            data->output[1] == 2.0f &&
            stats.used == sizeof(NetworkBuffers) &&
            stats.peak_used == stats.used &&
            stats.allocations == 1 &&
            stats.failures == 0;

        // Report
        std::snprintf(
            output,
            outputSize,

            "NETWORK LAB\n"
            "Profile: %s\n"
            "Network: 3 -> 4 -> 2\n"
            "H: %.1f %.1f %.1f %.1f\n"
            "Y: %.1f %.1f\n"
            "Used: %u B\n"
            "Peak: %u B\n"
            "Allocations: %u\n"
            "Test: %s\n",

            profile.name,

            data->hidden[0],
            data->hidden[1],
            data->hidden[2],
            data->hidden[3],

            data->output[0],
            data->output[1],

            (unsigned)stats.used,
            (unsigned)stats.peak_used,
            (unsigned)stats.allocations,

            passed ? "PASS" : "FAIL");

        return passed;
    }

}