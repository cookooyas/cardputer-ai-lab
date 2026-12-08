#pragma once

#include <cstddef>
#include <cstdint>

#include "storage/byte_reader.h"
#include "profiles/hardware_profile.h"

namespace tinyai
{

    using ClockMicros = std::uint32_t (*)();

    bool format_stream_model_report(
        ByteReader &reader,
        void *buffer,
        const HardwareProfile &profile,
        char *output,
        std::size_t outputSize,
        ClockMicros now_us);

}