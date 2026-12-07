#pragma once

#include <cstddef>
#include "profiles/hardware_profile.h"

namespace tinyai
{

    void format_profile_report(
        void *buffer,
        const HardwareProfile &profile,
        char *output,
        std::size_t outputSize);

}