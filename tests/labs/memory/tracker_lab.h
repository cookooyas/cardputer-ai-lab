#pragma once

#include <cstddef>
#include "profiles/hardware_profile.h"

namespace tinyai
{

    bool format_tracker_report(
        void *buffer,
        const HardwareProfile &profile,
        char *output,
        std::size_t outputSize);

}