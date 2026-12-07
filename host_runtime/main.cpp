#include <iostream>
#include <cstdlib>
#include <cstring>
#include "labs/math/dot_product_lab.h"

int main(int argc, char *argv[])
{

    // 1. 기본 프로필 설정
    tinyai::HardwareProfile profile =
        tinyai::windows_profile();

    // 2. 실행 매개변수 확인
    if (argc != 1)
    {

        if (argc != 3 ||
            std::strcmp(argv[1], "--profile") != 0)
        {

            std::cerr
                << "Usage: host_runtime "
                << "--profile windows|cardputer\n";

            return 1;
        }

        if (std::strcmp(argv[2], "windows") == 0)
        {

            profile = tinyai::windows_profile();
        }
        else if (
            std::strcmp(argv[2], "cardputer") == 0)
        {

            profile = tinyai::cardputer_profile();
        }
        else
        {

            std::cerr << "Unknown profile\n";
            return 1;
        }
    }

    // 3. 선택된 프로필에 맞게 메모리 확보
    void *buffer = std::malloc(
        profile.arena_bytes);

    if (buffer == nullptr)
    {
        std::cerr << "Arena allocation failed\n";
        return 1;
    }

    // 4. 공통 실험 코드 실행
    char report[384];

    bool passed = tinyai::format_dot_product_report(
        buffer,
        profile,
        report,
        sizeof(report));

    std::cout << report << std::endl;

    // 5. 시스템에 메모리 반환
    std::free(buffer);

    return passed ? 0 : 1;
}