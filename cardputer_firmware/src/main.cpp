#include <Arduino.h>
#include <M5Cardputer.h>
#include <esp_heap_caps.h>
#include "memory_lab.h"

std::size_t readCardputerHeap()
{

    return heap_caps_get_free_size(
        MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
}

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

    char report[384];

    tinyai::format_memory_report(
        report,
        sizeof(report),
        readCardputerHeap);

    lcd.print(report);
}

void loop()
{
    delay(1000);
}
/*
실제로는 1024B가 줄어든것이 아닌
1040B가 줄어들었다가 자원해제 때 원복됨
그 이유는 데이터 생성시 붙는 할당 오버헤드 때문.
따라서 최대한 하나의 블록 메모리영역을 선언해
이러한 오버헤드를 줄이는 것이 메모리 절약측면에서 이득
*/