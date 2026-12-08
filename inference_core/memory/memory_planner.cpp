#include "memory_planner.h"

#include <algorithm>
#include <limits>

namespace tinyai
{

    DenseMemoryPlan MemoryPlanner::createPlan(
        std::size_t inputSize,
        std::size_t outputSize,
        std::size_t arenaCapacity,
        std::size_t maxWeightBytes)
    {

        DenseMemoryPlan plan{};

        // 1. 잘못된 모델 크기 검증
        if (inputSize == 0 || outputSize == 0)
        {
            return plan;
        }

        // 정수 범위를 초과하는 계산 방지
        const std::size_t maxBytes =
            std::numeric_limits<std::size_t>::max();

        const std::size_t maxElements =
            maxBytes / sizeof(float);

        if (
            inputSize > maxElements || outputSize > (maxElements - inputSize) / 2)
        {
            return plan;
        }

        // 2. 가중치 한 행의 크기
        plan.row_bytes =
            inputSize * sizeof(float);

        if (outputSize > maxBytes / plan.row_bytes)
        {
            return plan;
        }

        // 3. Workspace 크기
        // Input + Output + Bias
        plan.workspace_bytes =
            (inputSize + 2 * outputSize) * sizeof(float);

        if (arenaCapacity < plan.workspace_bytes)
        {
            return plan;
        }

        // 4. 가중치에 사용할 수 있는 공간
        const std::size_t available =
            arenaCapacity - plan.workspace_bytes;

        const std::size_t budget =
            std::min(available, maxWeightBytes);

        // 5. Tile에 적재 가능한 행의 개수
        plan.tile_rows = std::min(
            outputSize,
            budget / plan.row_bytes);

        if (plan.tile_rows == 0)
        {
            return plan;
        }

        // 6. 최종 실행 계획 계산
        plan.tile_bytes =
            plan.tile_rows * plan.row_bytes;

        plan.tile_count =
            1 + (outputSize - 1) / plan.tile_rows;

        plan.required_bytes =
            plan.workspace_bytes + plan.tile_bytes;

        plan.executable = true;

        return plan;
    }

}