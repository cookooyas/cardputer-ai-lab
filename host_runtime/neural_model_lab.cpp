#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cstdlib>
#include <chrono>

#include "storage/byte_reader.h"
#include "memory/memory_arena.h"
#include "profiles/hardware_profile.h"
#include "nn/neural_language_model.h"

using namespace tinyai;

class HostFileReader : public ByteReader
{

private:
    std::ifstream file_;
    std::size_t size_ = 0;

public:
    explicit HostFileReader(const char *path)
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

    std::size_t size() const override
    {
        return size_;
    }

    bool read_at(
        std::size_t offset,
        void *destination,
        std::size_t bytes) override
    {

        if (!destination || offset > size_ || bytes > size_ - offset)
        {

            return false;
        }

        file_.clear();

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
};

int main(int argc, char **argv)
{

    HardwareProfile profile = windows_profile();

    std::string prompt = "hel";

    int tokens = 8;

    for (int i = 1; i < argc; ++i)
    {

        std::string arg = argv[i];

        if (i + 1 >= argc)
        {

            std::cerr << "Missing argument\n";

            return 1;
        }

        if (arg == "--profile")
        {

            std::string value = argv[++i];

            if (value == "windows")
            {

                profile = windows_profile();
            }
            else if (value == "cardputer")
            {

                profile = cardputer_profile();
            }
            else
            {

                std::cerr << "Invalid profile\n";

                return 1;
            }
        }
        else if (arg == "--prompt")
        {

            prompt = argv[++i];
        }
        else if (arg == "--tokens")
        {

            char *end = nullptr;

            long count = std::strtol(
                argv[++i],
                &end,
                10);

            if (*end != '\0' || count <= 0 || count > 10000)
            {

                std::cerr << "Invalid token count\n";

                return 1;
            }

            tokens = static_cast<int>(count);
        }
        else
        {

            std::cerr << "Unknown argument\n";

            return 1;
        }
    }

    HostFileReader reader(
        "model_artifacts/neural_model.bin");

    if (reader.size() == 0)
    {

        std::cerr << "MODEL OPEN FAILED\n";

        return 1;
    }

    std::vector<unsigned char> buffer(
        profile.arena_bytes);

    MemoryArena arena(
        buffer.data(),
        buffer.size());

    NeuralLanguageModel model(reader);

    if (!model.init(arena))
    {

        std::cerr << "MODEL INIT FAILED\n";

        return 1;
    }

    if (!model.start(prompt.c_str()))
    {

        std::cerr << "INVALID PROMPT\n";

        return 1;
    }

    std::cout << "=== NEURAL LANGUAGE MODEL ===\n";

    std::cout
        << "Profile: " << profile.name << "\n"
        << "Capacity: " << profile.arena_bytes << " B\n"
        << "Model: " << reader.size() << " B\n"
        << "Arena: " << arena.used() << " B\n"
        << "Prompt: " << prompt << "\n";

    std::string generated;

    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < tokens; ++i)
    {

        char ch;

        if (!model.next(ch))
        {

            std::cerr << "INFERENCE FAILED\n";

            return 1;
        }

        generated += ch;
    }

    auto end = std::chrono::steady_clock::now();

    double seconds =
        std::chrono::duration<double>(
            end - start)
            .count();

    std::cout << "\n=== GENERATION ===\n";

    std::cout
        << "Generated: " << generated << "\n"
        << "Full Text: " << prompt + generated << "\n"
        << "New Tokens: " << generated.size() << "\n"
        << "Reads: " << model.reads() << "\n"
        << "Read Bytes: " << model.bytes_read() << " B\n"
        << "Time: " << seconds << " s\n";

    if (seconds > 0)
    {

        std::cout
            << "Tokens/s: "
            << generated.size() / seconds
            << "\n";
    }

    return 0;
}