# Cardputer AI Lab

Cardputer ADV(ESP32-S3)에서 완전히 오프라인으로 동작하는 초소형 언어 모델과 자체 C/C++ 추론 엔진을 설계·구현하는 학습 프로젝트입니다.

기존 LLM을 단순히 설치하는 것이 아니라 모델의 수치 연산, 학습, 추론, 메모리 관리, 양자화, 하드웨어 이식의 원리를 직접 구현하고 검증하는 것을 목표로 합니다. 장기적으로는 전문 모델, SD카드 기반 장기 기억, 오프라인 음성 입력, 안전한 도구 실행 및 통합 오케스트레이터로 확장합니다.

## 1. 현재 개발 상태

- [x] Windows Python 3.13 및 프로젝트 전용 venv 구성
- [x] MSYS2 UCRT64 GCC/G++, CMake, Ninja 구성
- [x] PlatformIO 및 Cardputer ADV 펌웨어 빌드·업로드
- [x] 공통 C++ 코드의 PC 및 Cardputer 실행 검증 (`10 + 20 = 30`)
- [x] 프로젝트 디렉터리 구조 정리 및 재빌드 검증
- [ ] 실제 Cardputer 메모리 측정 및 제한 실행 모드 구현
- [ ] 모델 학습 및 C++ 추론 엔진 구현

> 초기 단계의 덧셈 테스트는 개발 환경 검증용입니다. 현재 LLM, Memory Arena, 자원 제한 모드, PyTorch 학습 환경은 아직 구현 또는 설치되지 않았습니다.

## 2. 아키텍처

```mermaid
flowchart TD
    T[model_training / Python] -->|Export| M[model_artifacts]
    M --> H[host_runtime / Windows]
    M --> F[cardputer_firmware / ESP32-S3]
    H --> N[Normal Mode]
    H --> C[Constrained Mode]
    N --> I[inference_core / C++]
    C --> I
    F --> I
    V[tests] --> I
```

그림은 목표 구조입니다. 현재는 공통 C++ 라이브러리와 두 실행 진입점까지만 검증되었습니다.

| 실행 환경 | 책임 |
| --- | --- |
| Python Training | PC 자원을 활용한 모델 설계, 학습, 양자화 및 가중치 변환 |
| Windows Host Runtime | 동일한 C++ 엔진으로 일반 실행과 자원 제한 실행 수행 |
| Cardputer Target Runtime | 실제 하드웨어에서 추론, 입출력 및 성능 검증 |

Windows의 두 모드는 별도 프로젝트나 추론 엔진이 아닙니다. 일반 모드와 제한 모드의 차이는 동일 엔진에 적용하는 자원 예산입니다. 일반 모드는 연산과 모델 자체의 정확성을 확인하고, 제한 모드는 자원 부족 및 메모리 관리 문제를 분리하여 확인합니다.

## 3. 디렉터리 구조

```text
cardputer-ai-lab/
├── model_training/         # Python 모델 설계·학습·변환
├── inference_core/         # 플랫폼 독립적인 C++ 추론 엔진
│   ├── operators.h
│   ├── operators.cpp
│   └── library.json
├── host_runtime/           # Windows 실행 진입점
│   └── main.cpp
├── cardputer_firmware/      # ESP32-S3 펌웨어
│   ├── platformio.ini
│   └── src/main.cpp
├── model_artifacts/        # 모델 데이터 및 변환 결과물
├── tests/                  # 단위·교차검증·자원 제한 테스트
├── docs/                   # 학습 기록 및 설계 문서
├── .gitignore
├── CMakeLists.txt          # PC용 빌드 설정
└── README.md
```

각 디렉터리의 상세 책임 및 구현 계획은 다음 문서에 정의합니다.

- [model_training](model_training/README.md)
- [inference_core](inference_core/README.md)
- [host_runtime](host_runtime/README.md)
- [cardputer_firmware](cardputer_firmware/README.md)
- [model_artifacts](model_artifacts/README.md)
- [tests](tests/README.md)
- [docs](docs/README.md)

`.venv/`, `build/`, `cardputer_firmware/.pio/`는 로컬에서 생성되며 Git에 포함하지 않습니다. README가 있는 폴더는 아직 구현 파일이 없어도 Git으로 관리됩니다.

## 4. 개발 환경 기준

| 구성 요소 | 초기 검증 환경 |
| --- | --- |
| OS / IDE | Windows x86-64 / VSCode |
| Git | 2.45.2.windows.1 |
| Python / pip | 3.13.5 / 25.1.1, venv 사용 (Conda 미사용) |
| PC C/C++ | MSYS2 UCRT64, GCC/G++ 16.2.0 |
| PC 빌드 | CMake 3.20 이상, Ninja, C++11 |
| PlatformIO Core | 6.2.0 (별도 Python 3.11.7 환경에서 확인) |
| ESP32 플랫폼 | espressif32@6.7.0 |
| Board / Framework | esp32-s3-devkitc-1 / Arduino |
| LCD·키보드 | M5Cardputer 라이브러리 |
| USB 포트 | 초기 검증 COM4 (PC마다 변경 가능) |

Git, Python, GCC 및 PlatformIO Core 버전은 초기 실측 기준이며 모두 고정 의존성이라는 뜻은 아닙니다. CMake/Ninja의 정확한 설치 버전은 기록되지 않았습니다. 현재 M5Cardputer Git 의존성은 커밋 해시로 고정되어 있지 않아 추후 재현성 개선이 필요합니다.

## 5. 저장소를 받은 후 개발 환경 구성

### 5.1 작업 위치 및 터미널 규칙

별도 안내가 없다면 **VSCode 일반 PowerShell, 프로젝트 최상위 디렉터리**에서 실행합니다. MSYS2 패키지 설치만 MSYS2 UCRT64 터미널에서 수행합니다. PlatformIO 명령이 인식되지 않으면 아래의 전용 터미널 또는 직접 실행 방법을 사용합니다.

처음 저장소를 받는 경우 Git을 설치한 후 다음과 같이 실행합니다. `<repository-url>`은 실제 원격 저장소 주소로 교체합니다.

**Windows PowerShell / 작업 폴더 (`$HOME\workspace` 예시)**

```powershell
New-Item -ItemType Directory -Force "$HOME\workspace" | Out-Null
Set-Location "$HOME\workspace"
git clone "<repository-url>" cardputer-ai-lab
Set-Location cardputer-ai-lab
code .
```

이미 clone한 경우에는 **프로젝트 최상위 / VSCode PowerShell**에서 작업 트리를 먼저 확인한 후 업데이트합니다.

```powershell
git status
git pull --ff-only
```

이후 PowerShell 명령의 기준 위치는 항상 `cardputer-ai-lab/`입니다. `Get-Location`으로 확인할 수 있습니다.

### 5.2 Python 설치 및 가상환경

**VSCode 일반 PowerShell / 프로젝트 최상위**

```powershell
py -0p
py -3.13 --version
```

Python 3.13이 없다면 [Python 공식 다운로드](https://www.python.org/downloads/windows/) 또는 다음 명령으로 설치하고 새 터미널에서 확인합니다.

```powershell
winget install --id Python.Python.3.13 --exact --source winget
```

가상환경을 아직 생성하지 않은 경우에만 다음 명령을 실행합니다.

```powershell
py -3.13 -m venv .venv
```

가상환경 활성화 및 검증:

```powershell
.\.venv\Scripts\Activate.ps1
python --version
python -m pip --version
python -c "import sys; print(sys.executable)"
```

실행 정책으로 활성화가 차단되면 조직 정책이 허용하는 경우 현재 PowerShell 세션에 한해서 다음을 적용합니다.

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

활성화 없이도 `.\.venv\Scripts\python.exe`를 직접 실행할 수 있습니다. VSCode에서는 Microsoft Python 확장(`ms-python.python`)을 설치하고 `Python: Select Interpreter`에서 `.venv\Scripts\python.exe`를 선택합니다.

초기 커밋에는 별도 Python 패키지나 `requirements.txt`가 필요하지 않습니다. NumPy/PyTorch는 학습 과정에서 도입하며, 그때 의존성 파일에 기록합니다. Conda 및 CUDA 설치는 현재 필수 사항이 아닙니다.

### 5.3 MSYS2 및 C/C++ 도구 설치

MSYS2가 없다면 **Windows PowerShell**에서 설치하거나 [공식 사이트](https://www.msys2.org/)를 이용합니다.

```powershell
winget install --id MSYS2.MSYS2 --exact
```

이제 Windows 시작 메뉴에서 **MSYS2 UCRT64 터미널**을 실행합니다. 아래 명령은 프로젝트 경로와 무관하게 이 터미널에서만 실행합니다.

```bash
pacman -Syu
```

업데이트 중 종료 안내가 나오면 UCRT64 터미널을 다시 열고 같은 업데이트 명령을 반복한 뒤 다음을 실행합니다.

```bash
pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja
```

Windows 사용자 `Path`에 `C:\msys64\ucrt64\bin`을 추가합니다(기본 MSYS2 설치 경로 기준). 기존 항목을 삭제하지 않습니다. VSCode를 완전히 종료하고 시작 메뉴에서 재실행합니다.

즉시 현재 터미널에서만 적용하려면 **VSCode 일반 PowerShell / 프로젝트 최상위**에서 다음을 실행합니다.

```powershell
$env:Path = "$env:Path;C:\msys64\ucrt64\bin"
```

확인:

```powershell
gcc --version
g++ --version
cmake --version
ninja --version
where.exe g++
```

### 5.4 PlatformIO 설치 및 연결

VSCode 확장 프로그램 `PlatformIO IDE` (`platformio.platformio-ide`)를 설치합니다. 이미 설치되어 있다면 재설치할 필요가 없습니다. PlatformIO 자체의 Python 환경은 프로젝트 `.venv`와 별개이므로 학습용 venv에 PlatformIO를 설치하지 않습니다.

**VSCode 일반 PowerShell / 프로젝트 최상위**에서 확인합니다.

```powershell
pio --version
pio system info
```

`pio`를 찾지 못하면 VSCode 명령 팔레트에서 `PlatformIO: Open PlatformIO Core CLI`를 실행하고 프로젝트 최상위로 이동하거나, 기본 Core 설치 경로를 이용해 PowerShell에서 직접 실행합니다.

```powershell
& "$HOME\.platformio\penv\Scripts\platformio.exe" --version
```

일반 PowerShell에서 `pio`를 계속 쓰고 싶다면 해당 경로를 사용자 Path에 추가하거나 현재 터미널에만 추가합니다. 가상환경 Python이 우선되도록 끝에 추가합니다.

```powershell
$env:Path = "$env:Path;$HOME\.platformio\penv\Scripts"
```

Core가 사용자 지정 경로에 설치되어 있다면 실제 경로를 사용합니다. `pio system info`로 확인합니다.

Cardputer를 데이터 통신 가능한 USB 케이블로 연결한 후:

```powershell
pio device list
```

표시된 COM 포트와 `cardputer_firmware/platformio.ini`의 `upload_port`가 일치하는지 확인합니다. 다른 PC라면 COM4를 그대로 가정하지 않습니다. 빌드에 필요한 패키지는 처음 빌드할 때 다운로드될 수 있으므로 인터넷 연결이 필요합니다. 최종 모델의 오프라인 실행 목표와 개발 도구 설치 요구사항은 별개입니다.

## 6. 초기 빌드 및 실행 검증

모든 명령은 **VSCode 일반 PowerShell / 프로젝트 최상위**에서 수행합니다. `pio`가 인식되지 않는 경우 5.4의 대안을 사용합니다.

### 6.1 Windows Host Runtime

```powershell
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=g++
cmake --build build
.\build\host_runtime.exe
```

예상 출력 (문자열 대소문자는 실제 소스 기준):

```text
Cardputer AI LAB - Host
Result: 30
```

### 6.2 Cardputer Target Runtime

```powershell
pio run -d cardputer_firmware
```

빌드 성공 및 Dependency Graph에 `TinyAIRuntime`이 포함되는지 확인합니다.

```powershell
pio run -d cardputer_firmware -t upload
```

> 업로드하면 현재 장치에 설치된 애플리케이션 펌웨어가 교체됩니다. 필요한 기존 펌웨어는 별도로 백업합니다.

LCD에서 `Result: 30`, `PASS`를 확인합니다. 화면 방향은 `cardputer_firmware/src/main.cpp`의 `lcd.setRotation()` 설정으로 조정할 수 있습니다.

## 7. 하드웨어 제약 및 검증 원칙

| 항목 | Cardputer ADV 기준 |
| --- | --- |
| MCU | ESP32-S3, 듀얼코어 Xtensa LX7, 최대 240 MHz |
| 물리 SRAM | 약 512 KiB (전부 애플리케이션 힙으로 사용 불가) |
| Flash | 8 MiB 전체 용량 (펌웨어·파티션 공간 포함) |
| PSRAM | 없음 |
| 추론용 RAM 예산 | 초기 제안 256 KiB, 실제 측정 이후 확정 |

이전 펌웨어 실험에서 약 350 KB Free Heap을 관찰했지만, 현재 구성의 실제 가용 메모리는 아직 측정하지 않았습니다.

- 같은 C++ 엔진을 PC와 실제 장치에서 공유합니다.
- 추론 엔진의 주요 메모리 할당은 공통 Memory Arena를 사용하도록 설계합니다. 스택·정적 데이터·할당기 외부 메모리도 별도로 검증합니다.
- Windows 제한 모드는 엔진의 논리적 메모리 예산을 검증합니다. 실제 CPU 성능, 물리 RAM 전체, FreeRTOS 스택, 메모리 단편화 및 주변 장치를 완전히 재현하지 않습니다.
- 모델 저장 크기와 실행 RAM, KV Cache(이전 토큰 연산 결과), 장기 기억 저장소를 구분합니다.
- 실제 장치의 Free Heap, 최소 Free Heap, 최대 연속 할당 가능 크기, Flash/SD 읽기 성능, 토큰 생성 속도를 검증해야 이식 완료로 판단합니다.

향후 Windows CLI 실행 예시 (아직 미구현):

```powershell
.\build\host_runtime.exe
.\build\host_runtime.exe --profile cardputer-adv
.\build\host_runtime.exe --ram-kib 128
```

## 8. 학습 및 개발 로드맵

| 단계 | 학습 내용 | 완료 기준 |
| --- | --- | --- |
| Phase 0 | 개발 환경 및 저장소 초기화 | 두 대상에서 공통 C++ 함수 실행 |
| Part 1 | 컴퓨터 메모리와 자원 제어 | 자체 Memory Arena, Hardware Profile, 사용량 추적, 제한 테스트 |
| Part 2 | 인공신경망 기초 | 벡터·행렬·뉴런·손실·역전파 구현 |
| Part 3 | 초소형 언어 모델 | 다음 문자 또는 토큰 생성 |
| Part 4 | Transformer | Attention, QKV, FFN, 정규화, 잔차 연결 구현 |
| Part 5 | LLM 추론 원리 | Prefill, Decode, KV Cache 비교 |
| Part 6 | 자체 C++ 추론 엔진 | Python 모델 변환 및 C++ 결과 비교 |
| Part 7 | Cardputer 이식 | 실제 장치에서 오프라인 토큰 생성 |
| Part 8 | 저수준 최적화 | INT8/INT4, Flash 매핑, SIMD, 듀얼코어의 적용 전후 검증 |
| Part 9 | 저장장치와 장기 기억 | SD 모델 스트리밍, 영구 기록 및 검색/RAG |
| Part 10 | 전문 모델 및 음성 인식 | 모델 전문화, 선택 실행, 오프라인 음성 명령 |
| Part 11 | 통합 AI 시스템 | 모델 라우팅, 권한 검증된 도구 실행, 결과 검증 |

Part 7이 최소 목표이며, 한국어 자유 발화 STT나 수백 MB 모델의 SD 스트리밍은 별도 연구 과제입니다. 실용적인 성능이나 구현 가능성을 미리 보장하지 않습니다.

## 9. 개발 및 Git 관리 규칙

- 하나의 Git 저장소에서 점진적으로 구현합니다. 수업마다 프로젝트를 복제하지 않습니다.
- 현재 사용하지 않는 하위 디렉터리는 필요한 수업에서 생성합니다.
- 공통 연산을 복사하지 않고 `inference_core/`에서 관리합니다.
- 학습 단계는 개념 → 작은 수치 예제 → 구현 → PC/장치 검증 → 결과 기록 순으로 진행합니다.
- `.venv/`, `build/`, `.pio/`, 실행 파일, IDE 개인 설정은 커밋하지 않습니다.
- 모델 산출물은 [model_artifacts 정책](model_artifacts/README.md)에 따라 관리합니다. 대형 가중치를 무조건 커밋하지 않습니다.

초기 커밋 전 확인 명령 (프로젝트 최상위 / VSCode PowerShell):

```powershell
git status --short
git add .
git diff --cached --stat
git diff --cached --name-only
```

README와 소스코드만 의도대로 등록됐는지 확인한 다음 커밋합니다.

```powershell
git commit -m "chore: initialize development environment and documentation"
```

커밋 후에는 `git status`와 `git log -1 --oneline`으로 확인합니다. 원격 저장소 연결은 `git remote -v`로 확인하며, 원격 주소 및 push 여부는 별도로 결정합니다.

## 10. 참고 문서

- [M5Stack Cardputer ADV](https://docs.m5stack.com/en/core/Cardputer-Adv)
- [PlatformIO run](https://docs.platformio.org/en/stable/core/userguide/cmd_run.html)
- [PlatformIO library dependencies](https://docs.platformio.org/en/latest/librarymanager/dependencies.html)
- [MSYS2 environments](https://www.msys2.org/docs/environments/)
- [CMake tutorial](https://cmake.org/cmake/help/latest/guide/tutorial/index.html)
- [Python venv](https://docs.python.org/3/library/venv.html)
- [cardputer-ai (참고 구현)](https://github.com/therezor/cardputer-ai)
- [cardputer-ai 개발 문서](https://github.com/therezor/cardputer-ai/blob/main/docs/DEVELOPING.md)

참고 프로젝트의 구조를 그대로 복제하는 대신, 직접 구현하고 측정한 뒤 필요한 최적화 기술을 비교·도입합니다.
