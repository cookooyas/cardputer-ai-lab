#include <Arduino.h>
#include <M5Cardputer.h>
#include <SPI.h>
#include <SD.h>
#include <esp_heap_caps.h>

#include <cstdint>

#include "storage/byte_reader.h"
#include "profiles/hardware_profile.h"
#include "labs/nn/tiled_model_lab.h"

using namespace tinyai;

constexpr int SD_SCK = 40;
constexpr int SD_MISO = 39;
constexpr int SD_MOSI = 14;
constexpr int SD_CS = 12;

constexpr std::uint32_t SD_SPI_HZ = 20000000;

class SdFileReader : public ByteReader
{

private:
    File &file_;

public:
    explicit SdFileReader(File &file);

    std::size_t size() const override;

    bool read_at(
        std::size_t offset,
        void *destination,
        std::size_t bytes) override;
};

SdFileReader::SdFileReader(File &file)
    : file_(file)
{
}

std::size_t SdFileReader::size() const
{
    return file_.size();
}

bool SdFileReader::read_at(
    std::size_t offset,
    void *destination,
    std::size_t bytes)
{

    std::size_t fileSize = size();

    if (
        !destination || offset > fileSize || bytes > fileSize - offset)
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

std::uint32_t device_now_us()
{
    return static_cast<std::uint32_t>(micros());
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

    SPI.begin(
        SD_SCK,
        SD_MISO,
        SD_MOSI,
        SD_CS);

    if (!SD.begin(SD_CS, SPI, SD_SPI_HZ))
    {
        lcd.println("SD INIT FAILED");
        return;
    }

    lcd.println("SD INIT OK");

    File file = SD.open(
        "/tiled_model.bin",
        FILE_READ);

    if (!file)
    {
        lcd.println("MODEL OPEN FAILED");
        SD.end();
        return;
    }

    SdFileReader reader(file);

    lcd.println("MODEL OPEN OK");

    const uint32_t caps =
        MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;

    HardwareProfile profile =
        cardputer_profile();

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

    char report[384] = {};

    bool passed = format_tiled_model_report(
        reader,
        buffer,
        profile,
        report,
        sizeof(report),
        device_now_us);

    heap_caps_free(buffer);

    file.close();
    SD.end();

    lcd.fillScreen(TFT_BLACK);
    lcd.setCursor(0, 0);

    lcd.setTextColor(
        passed ? TFT_GREEN : TFT_RED);

    lcd.print(report);
}

void loop()
{
    delay(1000);
}