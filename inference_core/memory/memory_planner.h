#pragma once

#include <cstddef>

namespace tinyai
{

    struct DenseMemoryPlan
    {

        std::size_t workspace_bytes;
        std::size_t row_bytes;

        std::size_t tile_rows;
        std::size_t tile_bytes;
        std::size_t tile_count;

        std::size_t required_bytes;

        bool executable;
    };

    class MemoryPlanner
    {

    public:
        static DenseMemoryPlan createPlan(
            std::size_t inputSize,
            std::size_t outputSize,
            std::size_t arenaCapacity,
            std::size_t maxWeightBytes);
    };

}