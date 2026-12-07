#pragma once

#include <cstddef>

namespace tinyai
{

    class ByteReader
    {

    public:
        virtual ~ByteReader() = default;

        virtual std::size_t size() const = 0;

        virtual bool read_at(
            std::size_t offset,
            void *destination,
            std::size_t bytes) = 0;
    };

}