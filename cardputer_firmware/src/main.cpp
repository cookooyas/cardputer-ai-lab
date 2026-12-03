#include <Arduino.h>
#include <M5Cardputer.h>
#include <esp_heap_caps.h>
#include <cstdint>
#include <cstddef>

const uint32_t CAPS =
    MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;

const size_t BLOCK_SIZE = 24 * 1024;
const size_t BLOCK_COUNT = 12;
const size_t RESERVE = 64 * 1024;
const size_t REQUEST_SIZE = 128 * 1024;

// 메모리 정렬 실험용 구조체
struct Sample
{
    uint8_t tag;
    uint32_t value;
};

// Heap 측정 결과를 저장하는 구조체
struct HeapInfo
{
    size_t free;
    size_t largest;
};

// 현재 Heap 상태 측정
HeapInfo readHeap()
{
    return {
        heap_caps_get_free_size(CAPS),
        heap_caps_get_largest_free_block(CAPS)};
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

    // 1. 최초 Heap 측정
    HeapInfo initial = readHeap();

    // 2. 메모리 블록 할당
    void *blocks[BLOCK_COUNT] = {};
    size_t allocated = 0;

    for (size_t i = 0; i < BLOCK_COUNT; i++)
    {

        HeapInfo current = readHeap();

        // 시스템을 위한 여유 메모리 확보
        if (current.free < BLOCK_SIZE + RESERVE + 64 ||
            current.largest < BLOCK_SIZE)
        {
            break;
        }

        blocks[i] = heap_caps_malloc(BLOCK_SIZE, CAPS);

        if (blocks[i] == nullptr)
        {
            break;
        }

        allocated++;
    }

    HeapInfo filled = readHeap();

    // 3. 짝수 인덱스 블록만 해제
    for (size_t i = 0; i < allocated; i += 2)
    {
        heap_caps_free(blocks[i]);
        blocks[i] = nullptr;
    }

    HeapInfo fragmented = readHeap();

    // 4. 큰 메모리 할당 시도
    const char *result = "SKIP";

    if (fragmented.free >= REQUEST_SIZE &&
        fragmented.largest < REQUEST_SIZE)
    {

#if defined(CONFIG_HEAP_ABORT_WHEN_ALLOCATION_FAILS) && CONFIG_HEAP_ABORT_WHEN_ALLOCATION_FAILS
        result = "ABORT CONFIG";
#else
        void *large = heap_caps_malloc(REQUEST_SIZE, CAPS);

        result = large == nullptr ? "FAIL" : "OK";

        if (large != nullptr)
        {
            heap_caps_free(large);
        }
#endif
    }

    // 5. 남아 있는 블록 모두 해제
    for (size_t i = 0; i < allocated; i++)
    {
        if (blocks[i] != nullptr)
        {
            heap_caps_free(blocks[i]);
            blocks[i] = nullptr;
        }
    }

    HeapInfo restored = readHeap();

    // 6. 결과 출력
    lcd.println("ALIGNMENT & FRAGMENTATION");

    lcd.printf("Struct Size : %u B\n",
               (unsigned)sizeof(Sample));

    lcd.printf("Alignment   : %u B\n",
               (unsigned)alignof(Sample));

    lcd.printf("Value Offset: %u B\n",
               (unsigned)offsetof(Sample, value));

    lcd.println();

    lcd.printf("Blocks: %u x 24 KiB\n",
               (unsigned)allocated);

    lcd.println("        Free / Largest");

    lcd.printf("Start : %u / %u\n",
               (unsigned)initial.free,
               (unsigned)initial.largest);

    lcd.printf("Filled: %u / %u\n",
               (unsigned)filled.free,
               (unsigned)filled.largest);

    lcd.printf("Holes : %u / %u\n",
               (unsigned)fragmented.free,
               (unsigned)fragmented.largest);

    lcd.printf("128 KiB Request: %s\n", result);

    lcd.printf("End   : %u / %u\n",
               (unsigned)restored.free,
               (unsigned)restored.largest);
}

void loop()
{
    delay(1000);
}