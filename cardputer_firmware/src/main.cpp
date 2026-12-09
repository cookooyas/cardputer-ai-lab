#include <Arduino.h>
#include <M5Cardputer.h>
#include <SPI.h>
#include <SD.h>
#include <esp_heap_caps.h>
#include <cstdint>

#include "storage/byte_reader.h"
#include "memory/memory_arena.h"
#include "profiles/hardware_profile.h"
#include "nn/neural_language_model.h"

using namespace tinyai;

constexpr int SD_SCK = 40;
constexpr int SD_MISO = 39;
constexpr int SD_MOSI = 14;
constexpr int SD_CS = 12;

constexpr std::uint32_t SD_SPI_HZ = 20000000;

// 최초 실행 설정
constexpr const char *PROMPT = "hel";

constexpr int MAX_NEW_TOKENS = 8;

class SdFileReader : public ByteReader
{

private:
    File &file_;

public:
    explicit SdFileReader(File &file)
        : file_(file) {}

    std::size_t size() const override
    {
        return file_.size();
    }

    bool read_at(
        std::size_t offset,
        void *destination,
        std::size_t bytes) override
    {

        std::size_t fileSize = size();

        if (!destination || offset > fileSize || bytes > fileSize - offset)
        {

            return false;
        }

        if (!file_.seek(offset))
        {
            return false;
        }

        std::size_t actualRead = file_.read(
            static_cast<uint8_t *>(destination),
            bytes);

        return actualRead == bytes;
    }
};

void run_model(
    File &file,
    void *buffer,
    const HardwareProfile &profile)
{

    auto &lcd = M5Cardputer.Display;

    SdFileReader reader(file);

    MemoryArena arena(
        buffer,
        profile.arena_bytes);

    NeuralLanguageModel model(reader);

    lcd.fillScreen(TFT_BLACK);
    lcd.setCursor(0, 0);

    lcd.setTextColor(TFT_CYAN);

    lcd.println("NEURAL LANGUAGE MODEL");

    lcd.setTextColor(TFT_WHITE);

    if (!model.init(arena))
    {

        lcd.setTextColor(TFT_RED);

        lcd.println("MODEL INIT FAILED");

        return;
    }

    if (!model.start(PROMPT))
    {

        lcd.setTextColor(TFT_RED);

        lcd.println("INVALID PROMPT");

        return;
    }

    lcd.printf(
        "Model: %lu B\n",
        static_cast<unsigned long>(
            reader.size()));

    lcd.printf(
        "Arena: %lu B\n",
        static_cast<unsigned long>(
            arena.used()));

    lcd.printf(
        "Prompt: %s\n\n",
        PROMPT);

    lcd.setTextColor(TFT_GREEN);

    lcd.println("Generated:");

    lcd.print(PROMPT);

    std::uint64_t elapsedUs = 0;

    int generated = 0;

    // 다음 토큰을 생성할 때마다 LCD에 출력
    for (int i = 0; i < MAX_NEW_TOKENS; ++i)
    {

        char ch;

        std::uint32_t start = micros();

        bool success = model.next(ch);

        elapsedUs += static_cast<std::uint32_t>(
            micros() - start);

        if (!success)
        {

            lcd.setTextColor(TFT_RED);

            lcd.println("\nINFERENCE FAILED");

            return;
        }

        lcd.print(ch);

        ++generated;
    }

    lcd.println();
    lcd.println();

    lcd.setTextColor(TFT_WHITE);

    lcd.printf("Tokens: %d\n", generated);

    lcd.printf(
        "Reads: %lu\n",
        static_cast<unsigned long>(
            model.reads()));

    lcd.printf(
        "Read: %lu B\n",
        static_cast<unsigned long>(
            model.bytes_read()));

    double seconds =
        static_cast<double>(elapsedUs) / 1000000.0;

    lcd.printf(
        "Time: %.3f s\n",
        seconds);

    if (seconds > 0)
    {

        lcd.printf(
            "Speed: %.2f tok/s\n",
            generated / seconds);
    }
}

void setup()
{

    auto cfg = M5.config();

    M5Cardputer.begin(cfg, true);

    auto &lcd = M5Cardputer.Display;

    lcd.setRotation(1);

    if (lcd.width() < lcd.height())
    {
        lcd.setRotation(0);
    }

    lcd.setTextSize(1);

    lcd.fillScreen(TFT_BLACK);

    lcd.setTextColor(TFT_WHITE);

    lcd.setCursor(0, 0);

    // SD카드 연결
    SPI.begin(
        SD_SCK,
        SD_MISO,
        SD_MOSI,
        SD_CS);

    if (!SD.begin(
            SD_CS,
            SPI,
            SD_SPI_HZ))
    {

        lcd.println("SD INIT FAILED");

        return;
    }

    lcd.println("SD INIT OK");

    // 모델 파일 열기
    File file = SD.open(
        "/neural_model.bin",
        FILE_READ);

    if (!file)
    {

        lcd.println("MODEL OPEN FAILED");

        SD.end();

        return;
    }

    lcd.println("MODEL OPEN OK");

    HardwareProfile profile =
        cardputer_profile();

    const uint32_t caps =
        MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;

    void *buffer = heap_caps_malloc(
        profile.arena_bytes,
        caps);

    if (!buffer)
    {

        lcd.println("ARENA ALLOCATION FAILED");

        file.close();

        SD.end();

        return;
    }

    // 언어 모델 실행
    run_model(
        file,
        buffer,
        profile);

    // 자원 해제
    heap_caps_free(buffer);

    file.close();

    SD.end();
}

void loop()
{

    delay(1000);
}