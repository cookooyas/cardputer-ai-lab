#include <iostream>
#include <cstdlib>
#include "memory/arena_lab.h"

int main()
{

    const std::size_t capacity = 256 * 1024;

    void *buffer = std::malloc(capacity);

    if (buffer == nullptr)
    {
        std::cerr << "Arena allocation failed\n";
        return 1;
    }

    char report[384];

    tinyai::format_arena_report(
        buffer,
        capacity,
        report,
        sizeof(report));

    std::cout << report << std::endl;

    std::free(buffer);

    return 0;
}