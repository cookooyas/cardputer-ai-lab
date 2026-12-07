#include <Arduino.h>
#include <M5Cardputer.h>

#include <SPI.h>
#include <SD.h>
#include <esp_heap_caps.h>

#include "storage/byte_reader.h"
#include "profiles/hardware_profile.h"
#include "labs/nn/stream_model_lab.h"

using namespace tinyai;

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

    if (!destination ||
        offset > fileSize ||
        bytes > fileSize - offset)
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

    // 1. Cardputer 및 LCD 초기화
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
        40, // SCK
        39, // MISO
        14, // MOSI
        12  // CS
    );

    if (!SD.begin(12, SPI, 4000000))
    {

        lcd.println("SD INIT FAILED");

        return;
    }

    lcd.println("SD INIT OK");

    // 3. 모델 파일 열기
    File file = SD.open(
        "/stream_model.bin",
        FILE_READ);

    if (!file)
    {

        lcd.println("MODEL OPEN FAILED");

        SD.end();

        return;
    }

    SdFileReader reader(file);

    lcd.println("MODEL OPEN OK");

    // 4. 실제 내부 RAM 확인
    const uint32_t caps =
        MALLOC_CAP_INTERNAL |
        MALLOC_CAP_8BIT;

    std::size_t heapBefore =
        heap_caps_get_free_size(caps);

    std::size_t largestBlock =
        heap_caps_get_largest_free_block(caps);

    // 5. Memory Arena용 공간 확보
    HardwareProfile profile =
        cardputer_profile();

    void *buffer = heap_caps_malloc(
        profile.arena_bytes,
        caps);

    if (!buffer)
    {

        lcd.println("ARENA ALLOCATION FAILED");

        lcd.printf(
            "Free: %u B\n",
            (unsigned)heapBefore);

        lcd.printf(
            "Largest: %u B\n",
            (unsigned)largestBlock);

        file.close();
        SD.end();

        return;
    }

    // 6. 공통 추론 로직 실행
    char report[384] = {};

    unsigned long start = millis();

    bool passed = format_stream_model_report(
        reader,
        buffer,
        profile,
        report,
        sizeof(report));

    unsigned long elapsed = millis() - start;

    // 7. 자원 반환
    heap_caps_free(buffer);

    file.close();
    SD.end();

    // 8. LCD 결과 출력
    lcd.fillScreen(TFT_BLACK);
    lcd.setCursor(0, 0);

    lcd.setTextColor(
        passed ? TFT_GREEN : TFT_RED);

    lcd.print(report);

    lcd.setTextColor(TFT_WHITE);

    lcd.printf(
        "Elapsed: %lu ms\n",
        elapsed);

    lcd.printf(
        "Heap Before: %u B\n",
        (unsigned)heapBefore);

    lcd.printf(
        "Largest: %u B\n",
        (unsigned)largestBlock);
}

void loop()
{

    delay(1000);
}