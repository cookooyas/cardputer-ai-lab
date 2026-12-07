#include "memory_lab.h"
#include <cstdio>
#include <new>

namespace tinyai
{

    void format_memory_report(
        char *output,
        std::size_t capacity,
        HeapReader read_heap)
    {
        const std::size_t count = 256;

        // 1. Stack
        float stackValues[count] = {};

        // 2. Static
        static float staticValues[count] = {};

        // 3. 동적 할당 이전 Heap 측정
        std::size_t before =
            read_heap ? read_heap() : 0;

        // 4. Heap 메모리 할당
        float *heapValues =
            new (std::nothrow) float[count];

        bool allocated = heapValues != nullptr;

        // 5. 동적 할당 이후 Heap 측정
        std::size_t afterAlloc =
            read_heap ? read_heap() : 0;

        // 6. 해제하기 전에 Heap 주소 기록
        char heapAddress[32];

        std::snprintf(
            heapAddress,
            sizeof(heapAddress),
            "%p",
            static_cast<void *>(heapValues));

        // 7. Heap 메모리 해제
        delete[] heapValues;
        heapValues = nullptr;

        // 8. 해제 이후 Heap 측정
        std::size_t afterFree =
            read_heap ? read_heap() : 0;

        // 9. Heap 측정 결과 생성
        char stats[128];

        if (read_heap)
        {
            std::snprintf(
                stats,
                sizeof(stats),
                "Before : %u B\n"
                "Alloc  : %u B\n"
                "Free   : %u B\n",
                (unsigned)before,
                (unsigned)afterAlloc,
                (unsigned)afterFree);
        }
        else
        {
            std::snprintf(
                stats,
                sizeof(stats),
                "Heap stats: N/A\n");
        }

        // 10. 최종 결과 생성
        std::snprintf(
            output,
            capacity,

            "MEMORY LAB\n"
            "Array size: %u B\n"
            "\n"
            "Stack : %p\n"
            "Static: %p\n"
            "Heap  : %s\n"
            "Alloc : %s\n"
            "\n"
            "%s",

            (unsigned)sizeof(stackValues),
            static_cast<void *>(stackValues),
            static_cast<void *>(staticValues),
            heapAddress,
            allocated ? "OK" : "FAIL",
            stats);
    }

}