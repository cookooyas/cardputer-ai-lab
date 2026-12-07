#include "matrix_ops.h"
#include "vector_ops.h"

namespace tinyai
{

    void matrix_multiply(
        const float *a,
        const float *b,
        float *c,
        std::size_t m,
        std::size_t k,
        std::size_t n,
        float *scratch)
    {

        // 1. B의 각 열을 순회
        for (std::size_t j = 0; j < n; j++)
        {

            // 2. B의 열 데이터를 Scratch에 복사
            for (std::size_t p = 0; p < k; p++)
            {

                scratch[p] = b[p * n + j];
            }

            // 3. A의 각 행을 순회
            for (std::size_t i = 0; i < m; i++)
            {

                // 4. A의 현재 행 시작 주소
                const float *row = a + i * k;

                // 5. 내적 결과를 C에 저장
                c[i * n + j] = dot_product(
                    row,
                    scratch,
                    k);
            }
        }
    }

}