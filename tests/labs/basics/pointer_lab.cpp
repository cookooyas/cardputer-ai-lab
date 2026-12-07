#include "pointer_lab.h"
#include <cstdio>

namespace tinyai
{

    void format_pointer_report(
        char *output,
        std::size_t capacity)
    {
        // 1. 배열 생성
        float values[3] = {1.0f, 2.0f, 3.0f};

        // 2. 배열의 첫 번째 원소를 가리키는 포인터
        float *p = values;

        // 3. 변경 전 값 저장
        float before = values[1];

        // 4. 포인터를 이용한 배열 값 변경
        *(p + 1) = 99.0f;

        // 5. 실험 결과 문자열 생성
        std::snprintf(
            output,
            capacity,

            "POINTER LAB\n"
            "p     : %p\n"
            "p + 1 : %p\n"
            "p + 2 : %p\n"
            "&p    : %p\n"
            "\n"
            "*p       : %.1f\n"
            "*(p + 1) : %.1f\n"
            "*(p + 2) : %.1f\n"
            "a[1] : %.1f -> %.1f\n",

            static_cast<void *>(p),
            static_cast<void *>(p + 1),
            static_cast<void *>(p + 2),
            static_cast<void *>(&p),

            *p,
            *(p + 1),
            *(p + 2),

            before,
            values[1]);
    }

}