#include <Arduino.h>
#include <M5Cardputer.h>
#include "pointer_lab.h"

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

    tinyai::format_pointer_report(report, sizeof(report));
    lcd.print(report);
}

void loop()
{
    delay(1000);
}

/*
char      : 1 B
int       : 4 B
long      : 4 B
long long : 8 B
float     : 4 B
double    : 8 B
pointer   : 4 B
size_t    : 4 B
array     : 12 B

a[0]: 0f3fcebf64
a[1]: 0f3fcebf68
a[2]: 0f3fcebf6c
*/