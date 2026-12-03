#include <Arduino.h>
#include <M5Cardputer.h>
#include "operators.h"

void setup()
{
    auto cfg = M5.config();
    M5Cardputer.begin(cfg);

    auto &lcd = M5Cardputer.Display;

    lcd.setRotation(1);
    lcd.fillScreen(TFT_BLACK);
    lcd.setTextColor(TFT_WHITE);
    lcd.setTextSize(2);
    lcd.setCursor(10, 10);

    int result = tinyai::add(10, 20);

    lcd.println("AI LAB - Target");
    lcd.println();
    lcd.printf("Result: %d\n", result);

    if (result == 30)
    {
        lcd.setTextColor(TFT_GREEN);
        lcd.println("PASS");
    }
}

void loop()
{
    delay(1000);
}