# Host Runtime

[← 프로젝트 README](../README.md)

## 역할

Windows PC에서 [`inference_core/`](../inference_core/README.md)를 실행하는 애플리케이션입니다. 학습된 모델을 C++ 엔진으로 실행하고, 연산 결과를 디버깅하며, Cardputer에 이식하기 전에 자원 예산을 검증하는 역할을 합니다.

모델을 학습하는 곳이 아니며, 테스트 코드만 모아두는 [`tests/`](../tests/README.md)와도 역할이 다릅니다.

## 현재 실행

`main.cpp`가 PC용 진입점입니다. 현재 `tinyai::add(10, 20)`을 호출하고 결과를 콘솔에 표시합니다.

**터미널:** VSCode 일반 PowerShell  
**위치:** 프로젝트 최상위 (`cardputer-ai-lab/`)

```powershell
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=g++
cmake --build build
.\build\host_runtime.exe
```

예상 출력:

```text
Cardputer AI LAB - Host
Result: 30
```

초기 설정이 생성된 뒤에는 일반적인 소스 변경 시 `cmake --build build`만 실행하면 됩니다.

## 향후 실행 모드

| 모드 | 목적 |
| --- | --- |
| Normal | 엔진에 Cardputer 예산을 적용하지 않고 모델·연산 자체의 정확성 검증 |
| Constrained | 동일 엔진에 논리적 RAM/저장공간 예산을 적용하고 실패 조건 검증 |

두 모드 모두 동일한 실행 프로그램과 `inference_core`를 사용합니다. 별도 추론 엔진이나 별도 Windows 프로젝트를 만들지 않습니다.

목표 CLI 예시 (아직 지원하지 않는 옵션):

```powershell
.\build\host_runtime.exe --profile cardputer-adv
.\build\host_runtime.exe --ram-kib 128
```

제한 모드의 초기 RAM 예산은 256 KiB를 검토하되 실제 Cardputer 실측 결과를 기반으로 확정합니다. Windows 프로세스 전체를 256 KiB로 제한하거나 Xtensa CPU 성능을 정확히 모방하는 것이 아닙니다.

## 향후 구성 및 규칙

- `cli/`: 명령행 인수, 자원 제한 프로필 선택 (예정).
- `platform/`: Windows 콘솔, 파일 및 시간 측정 등 플랫폼 기능 (예정).
- 모델 연산과 Memory Arena 자체는 `inference_core/`에서 관리합니다.
- 기능 검증용 테스트와 예상값은 `tests/`로 분리합니다.
