# Cardputer Firmware

[← 프로젝트 README](../README.md)

## 역할

Cardputer ADV(ESP32-S3)에서 공통 C++ 추론 엔진을 실행하기 위한 펌웨어입니다. 하드웨어 초기화, LCD·키보드, Flash·SD카드, 실제 메모리 상태와 성능 측정을 담당합니다. AI 핵심 연산은 이 디렉터리에 복제하지 않습니다.

## 현재 구성

| 항목 | 값 |
| --- | --- |
| PlatformIO 환경 | `cardputer-adv` |
| 플랫폼 | `espressif32@6.7.0` |
| 보드 | `esp32-s3-devkitc-1` |
| 프레임워크 | Arduino |
| 업로드 속도 | 1500000 |
| 모니터 속도 | 115200 |
| 초기 USB 포트 | COM4 (현재 PC 기준) |
| 외부 하드웨어 라이브러리 | M5Cardputer |
| 공통 엔진 | `symlink://../inference_core` |

`platformio.ini`가 빌드 설정이며 `src/main.cpp`가 Arduino의 `setup()`/`loop()` 진입점입니다. 현재 정수 덧셈 및 LCD 출력만 검증했습니다. M5Cardputer 의존성은 아직 고정된 Git 커밋을 사용하지 않으므로 추후 버전을 기록해야 합니다.

## 빌드 및 업로드

**터미널:** VSCode 일반 PowerShell (`pio` 사용 가능 상태)  
**위치:** 프로젝트 최상위 (`cardputer-ai-lab/`), `cd cardputer_firmware` 불필요

```powershell
pio --version
pio device list
pio run -d cardputer_firmware
```

일반 PowerShell에서 `pio`가 인식되지 않으면 상위 README의 CLI 경로 설정을 이용하거나 PlatformIO Core CLI 터미널을 열고 프로젝트 최상위로 이동합니다. 예를 들어 기본 설치 경로라면 PowerShell에서 `& "$HOME\.platformio\penv\Scripts\platformio.exe" run -d cardputer_firmware`로 직접 실행할 수 있습니다.

실제 USB 포트가 COM4와 다르면 `platformio.ini`의 `upload_port`를 조정한 후 실행합니다.

```powershell
pio run -d cardputer_firmware -t upload
```

기존 애플리케이션 펌웨어가 교체됩니다. 필요한 기존 펌웨어는 업로드 전 백업합니다.

### 검증 기준

- 빌드 로그에서 `TinyAIRuntime` 의존성이 확인되고 `[SUCCESS]`가 출력됩니다.
- LCD에 `AI LAB - Target`, `Result: 30`, `PASS`가 표시됩니다.
- 화면 방향이 다르면 `src/main.cpp`의 `lcd.setRotation()` 값을 조정합니다.

`cardputer_firmware/.pio/`는 자동 생성되는 빌드 및 의존성 캐시이므로 Git에서 제외합니다.

## 하드웨어 제약

ESP32-S3 듀얼코어 Xtensa LX7, 최대 240 MHz, 물리 SRAM 약 512 KiB, Flash 8 MiB, PSRAM 없음 기준으로 설계합니다. 전체 SRAM 및 Flash를 모델에 사용할 수 있는 것은 아닙니다. 실제 내부 힙, 연속 할당 가능 블록, 스택과 파티션 사용량을 측정하여 모델의 예산을 설정합니다.

## 향후 구성

| 경로 | 책임 |
| --- | --- |
| `src/platform/` | ESP32 메모리, 시간 측정, Flash/SD 접근 |
| `src/ui/` | LCD 및 물리 키보드 입력·출력 |

추후 저수준 최적화 단계에서 Native ESP-IDF 전환을 검토합니다. 현재는 Arduino 기반을 유지하며 공통 엔진의 하드웨어 독립성을 지킵니다.

최종 검증은 USB 또는 PC의 도움 없이 Cardputer가 직접 모델을 실행하고 토큰을 생성하는 것입니다. 최초 빌드 성공과 LLM 구동 성공은 별개의 기준입니다.
