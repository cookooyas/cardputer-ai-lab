#pragma once

#include <cstddef>

#include "storage/byte_reader.h"
#include "profiles/hardware_profile.h"

namespace tinyai
{

    bool format_trained_model_report(
        ByteReader &reader,
        void *buffer,
        const HardwareProfile &profile,
        char *output,
        std::size_t outputSize);

}