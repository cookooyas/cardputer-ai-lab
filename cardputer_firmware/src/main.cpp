#include <Arduino.h>
#include <M5Cardputer.h>
#include <esp_heap_caps.h>
#include "labs/math/dot_product_lab.h"

const uint32_t CAPS =
    MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;

void setup()
{

    auto cfg = M5.config();
    M5Cardputer.begin(cfg);

    auto &lcd = M5Cardputer.Display;

    lcd.setRotation(1);

    if (lcd.width() < lcd.height())
    {
        lcd.setRotation(0);
    }

    lcd.fillScreen(TFT_BLACK);
    lcd.setTextColor(TFT_WHITE);
    lcd.setTextSize(1);
    lcd.setCursor(5, 5);

    const tinyai::HardwareProfile profile =
        tinyai::cardputer_profile();

    const std::size_t capacity = profile.arena_bytes;
    // Arena 확보 이전 Heap
    std::size_t before =
        heap_caps_get_free_size(CAPS);

    void *buffer =
        heap_caps_malloc(capacity, CAPS);

    if (buffer == nullptr)
    {
        lcd.println("Arena allocation failed");
        return;
    }

    // Arena 확보 이후 Heap
    std::size_t afterAlloc =
        heap_caps_get_free_size(CAPS);

    char report[384];

    tinyai::format_dot_product_report(
        buffer,
        profile,
        report,
        sizeof(report));

    // Arena 전체 해제
    heap_caps_free(buffer);

    std::size_t afterFree =
        heap_caps_get_free_size(CAPS);

    lcd.print(report);

    lcd.printf("Heap Before: %u\n", (unsigned)before);
    lcd.printf("Heap Arena : %u\n", (unsigned)afterAlloc);
    lcd.printf("Heap End   : %u\n", (unsigned)afterFree);
}

void loop()
{
    delay(1000);
}