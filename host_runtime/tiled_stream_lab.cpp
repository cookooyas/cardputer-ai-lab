#include "storage/byte_reader.h"
#include "profiles/hardware_profile.h"
#include "labs/nn/tiled_model_lab.h"

#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cstdint>
#include <cerrno>

using namespace tinyai;

class HostFileReader : public ByteReader
{

private:
    std::ifstream file_;
    std::size_t size_ = 0;

public:
    explicit HostFileReader(const char *path);

    std::size_t size() const override;

    bool read_at(
        std::size_t offset,
        void *destination,
        std::size_t bytes) override;
};

HostFileReader::HostFileReader(const char *path)
    : file_(
          path,
          std::ios::binary | std::ios::ate)
{

    if (file_)
    {

        std::streamoff end = file_.tellg();

        if (end >= 0)
        {
            size_ = static_cast<std::size_t>(end);
        }
    }
}

std::size_t HostFileReader::size() const
{
    return size_;
}

bool HostFileReader::read_at(
    std::size_t offset,
    void *destination,
    std::size_t bytes)
{

    if (
        !destination || offset > size_ || bytes > size_ - offset)
    {
        return false;
    }

    file_.seekg(
        static_cast<std::streamoff>(offset),
        std::ios::beg);

    if (!file_)
    {
        return false;
    }

    file_.read(
        static_cast<char *>(destination),
        static_cast<std::streamsize>(bytes));

    return static_cast<bool>(file_);
}

std::uint32_t host_now_us()
{

    auto now = std::chrono::steady_clock::now();

    return static_cast<std::uint32_t>(
        std::chrono::duration_cast<
            std::chrono::microseconds>(now.time_since_epoch())
            .count());
}

int main(int argc, char *argv[])
{

    if (
        (argc != 3 && argc != 5) || std::strcmp(argv[1], "--profile") != 0)
    {

        std::printf(
            "Usage: --profile windows|cardputer "
            "[--arena-kib N]\n");

        return 1;
    }

    bool windows =
        std::strcmp(argv[2], "windows") == 0;

    bool cardputer =
        std::strcmp(argv[2], "cardputer") == 0;

    if (!windows && !cardputer)
    {
        return 1;
    }

    HardwareProfile profile =
        windows
            ? windows_profile()
            : cardputer_profile();

    // Arena 용량을 직접 지정하는 옵션
    if (argc == 5)
    {

        if (
            std::strcmp(argv[3], "--arena-kib") != 0 || argv[4][0] < '0' || argv[4][0] > '9')
        {

            std::printf("Invalid arena option\n");
            return 1;
        }

        char *end = nullptr;

        errno = 0;

        unsigned long kib =
            std::strtoul(argv[4], &end, 10);

        if (
            errno != 0 || *end != '\0' || kib == 0 || kib > profile.arena_bytes / 1024)
        {

            std::printf("Invalid arena capacity\n");
            return 1;
        }

        profile.arena_bytes =
            static_cast<std::size_t>(kib) * 1024;
    }

    HostFileReader reader(
        "model_artifacts/tiled_model.bin");

    void *buffer = std::malloc(
        profile.arena_bytes);

    if (!buffer)
    {

        std::printf("Arena allocation failed\n");
        return 1;
    }

    char report[384] = {};

    bool passed = format_tiled_model_report(
        reader,
        buffer,
        profile,
        report,
        sizeof(report),
        host_now_us);

    std::printf("Profile: %s\n", profile.name);
    std::printf("%s", report);

    std::free(buffer);

    return passed ? 0 : 1;
}