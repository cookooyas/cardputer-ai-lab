#include <Arduino.h>
#include <M5Cardputer.h>
#include <SPI.h>
#include <SD.h>
#include <esp_heap_caps.h>

#include <cstdint>

#include "storage/byte_reader.h"
#include "profiles/hardware_profile.h"
#include "labs/nn/trained_model_lab.h"

using namespace tinyai;

// SD카드 설정
constexpr int SD_SCK = 40;
constexpr int SD_MISO = 39;
constexpr int SD_MOSI = 14;
constexpr int SD_CS = 12;

constexpr std::uint32_t SD_SPI_HZ =
    20000000;

// SD 파일 읽기 구현체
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

void setup()
{

    // 1. Cardputer 초기화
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

    // 2. SD카드 초기화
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

    // 3. 학습된 모델 파일 열기
    File file = SD.open(
        "/trained_dense_model.bin",
        FILE_READ);

    if (!file)
    {

        lcd.println("MODEL OPEN FAILED");

        SD.end();

        return;
    }

    SdFileReader reader(file);

    lcd.println("MODEL OPEN OK");

    // 4. Arena용 내부 RAM 확보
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

    // 5. 학습 모델 추론
    char report[384] = {};

    bool passed =
        format_trained_model_report(
            reader,
            buffer,
            profile,
            report,
            sizeof(report));

    // 6. 자원 반환
    heap_caps_free(buffer);

    file.close();

    SD.end();

    // 7. LCD 결과 출력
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