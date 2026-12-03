#include "type_sizes.h"
#include <cstdio>

namespace tinyai
{

    void format_type_report(char *output, std::size_t capacity)
    {

        float values[3] = {1.0f, 2.0f, 3.0f};

        std::snprintf(
            output,
            capacity,

            "char      : %u B\n"
            "int       : %u B\n"
            "long      : %u B\n"
            "long long : %u B\n"
            "float     : %u B\n"
            "double    : %u B\n"
            "pointer   : %u B\n"
            "size_t    : %u B\n"
            "array     : %u B\n"
            "\n"
            "a[0]: %p\n"
            "a[1]: %p\n"
            "a[2]: %p\n",

            (unsigned)sizeof(char),
            (unsigned)sizeof(int),
            (unsigned)sizeof(long),
            (unsigned)sizeof(long long),
            (unsigned)sizeof(float),
            (unsigned)sizeof(double),
            (unsigned)sizeof(void *),
            (unsigned)sizeof(std::size_t),
            (unsigned)sizeof(values),

            static_cast<void *>(&values[0]),
            static_cast<void *>(&values[1]),
            static_cast<void *>(&values[2]));
    }
}