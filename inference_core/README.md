# Inference Core

[← 프로젝트 README](../README.md)

## 역할

Windows와 Cardputer가 공유하는 플랫폼 독립적인 C++ 추론 엔진입니다. 신경망 계산, 메모리 관리, 모델 구조, 토큰 생성 등 핵심 로직은 이곳에 한 번만 구현합니다.

## 현재 파일

| 파일 | 역할 |
| --- | --- |
| `operators.h` | 공통 연산 함수 선언 |
| `operators.cpp` | 공통 연산 함수 구현 (`tinyai::add`) |
| `library.json` | PlatformIO 로컬 라이브러리 설정 (`TinyAIRuntime`) |

현재 검증된 연산은 정수 덧셈뿐이며 신경망이나 자체 메모리 관리자는 아직 없습니다. 기존 네임스페이스 `tinyai`와 라이브러리 이름은 유지합니다.

## 빌드 연결 방식

독립 실행 프로그램이 아니라 라이브러리입니다.

- PC: 최상위 `CMakeLists.txt`에서 `tinyai` 정적 라이브러리로 빌드하고 `host_runtime`에 링크합니다.
- Cardputer: `cardputer_firmware/platformio.ini`의 `symlink://../inference_core`로 원본을 참조합니다.

**VSCode 일반 PowerShell / 프로젝트 최상위**에서 검증합니다.

```powershell
cmake --build build
.\build\host_runtime.exe
pio run -d cardputer_firmware
```

`build/`가 아직 없으면 상위 README의 CMake configure 명령을 먼저 실행합니다. `pio`가 인식되지 않으면 상위 README의 PlatformIO 실행 방법을 참고합니다.

## 향후 구성

| 경로 | 책임 |
| --- | --- |
| `operators/` | 내적, 벡터·행렬 및 신경망 수치 연산 |
| `memory/` | Memory Arena, 정렬, 할당 실패 처리, 사용량 및 최고점 추적 |
| `profiles/` | 하드웨어별 논리적 자원 예산과 제한 설정 |
| `tokenizer/` | 문자열과 토큰 ID의 변환 |
| `models/` | 모델 구조, 설정, 가중치 로딩 및 검증 |
| `engine/` | Prefill, Decode, KV Cache, 토큰 생성 |

하위 폴더는 관련 기능 구현 시 추가하고, 현재 `operators.h/.cpp`는 그대로 유지합니다.

## 개발 규칙

- 초기에는 C++11과 표준 라이브러리를 중심으로 작성합니다.
- Arduino, M5Cardputer, Windows API 등 특정 플랫폼 의존성은 핵심 코드에 직접 넣지 않습니다. 필요한 입출력 및 저장장치 접근은 실행 환경에서 제공하도록 설계합니다.
- 주요 추론 메모리 할당을 공통 관리자에 집중시키고, 정렬·할당 실패·최대 사용량을 추적합니다. 스택, 정적 데이터, 외부 라이브러리 할당은 별도 검증 대상으로 관리합니다.
- Memory Arena의 예산 초과는 명시적으로 실패 처리하고 임의로 일반 힙으로 우회하지 않는 것을 목표로 합니다.
- 초기에는 읽기 쉬운 기준 연산을 구현하고 이후 양자화나 SIMD 최적화 경로를 추가합니다.
- 양쪽 실행 환경과 테스트에서 동일한 핵심 코드가 사용되어야 합니다.

제한 모드의 세부 정책은 Part 1 실측 이후 확정합니다. PC에서 메모리 예산을 통과하는 것만으로 실제 하드웨어 호환성이 보장되지는 않습니다.
