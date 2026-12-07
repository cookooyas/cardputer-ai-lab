#pragma once

#include <cstddef>

namespace tinyai
{

    struct HardwareProfile
    {

        const char *name;
        std::size_t arena_bytes;
    };

    HardwareProfile windows_profile();

    HardwareProfile cardputer_profile();

}