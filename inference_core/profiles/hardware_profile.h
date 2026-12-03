#pragma once

#include <cstddef>

namespace tinyai
{

    struct HardwareProfile
    {
        const char *name;
        std::size_t arena_bytes;
    };

    inline HardwareProfile windows_profile()
    {

        return {
            "windows",
            16 * 1024 * 1024};
    }

    inline HardwareProfile cardputer_profile()
    {

        return {
            "cardputer",
            256 * 1024};
    }

}