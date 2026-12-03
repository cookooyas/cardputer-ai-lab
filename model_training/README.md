# Model Training

[← 프로젝트 README](../README.md)

## 역할

Python으로 신경망의 원리를 구현하고 데이터 준비, 학습, 검증, 양자화 및 C++용 모델 변환을 수행합니다. 모델 학습은 Windows PC에서 수행하며 Cardputer의 하드웨어 제약을 직접 적용하지 않습니다. 다만 최종 모델의 파라미터 수, 가중치 용량, 컨텍스트 길이 등은 대상 장치의 제약을 고려하여 설계합니다.

## 현재 상태

Python 3.13.5 및 프로젝트 전용 `.venv`가 검증되었습니다. 이 폴더에는 아직 학습 코드가 없습니다. NumPy, PyTorch 및 GPU 관련 패키지는 실제 수업에서 필요한 시점에 설치합니다.

## 개발 환경 사용

**터미널:** VSCode 일반 PowerShell  
**위치:** 프로젝트 최상위 (`cardputer-ai-lab/`)

최초 venv 생성 방법은 [상위 README의 환경 구성](../README.md#5-저장소를-받은-후-개발-환경-구성)을 참고합니다.

```powershell
.\.venv\Scripts\Activate.ps1
python --version
python -m pip --version
```

활성화가 차단되거나 필요하지 않다면 `.\.venv\Scripts\python.exe`를 직접 사용할 수 있습니다. 파일이 추가된 후에는 `python model_training/<파일명>.py` 형태로 프로젝트 최상위에서 실행합니다(파일명은 실제 작성한 이름으로 교체).

## 향후 구성

| 경로 | 책임 |
| --- | --- |
| `datasets/` | 학습 데이터 준비 및 전처리 |
| `models/` | 뉴런, 언어 모델, Transformer 구조 |
| `training/` | 손실 함수, 경사하강법, 학습·검증 루프 |
| `quantization/` | FP32 → INT8/INT4 변환 및 오차 측정 |
| `export/` | C++에서 읽을 수 있는 모델 형식으로 변환 |

실제 구현 시 생성할 하위 디렉터리이며, 현재 미구현입니다.

## 입출력 및 규칙

- 입력: 학습 데이터, 모델 설정, 난수 시드 등.
- 출력: 가중치, 모델 설정, 토크나이저 및 참조 연산 결과.
- 모델 결과물은 [`model_artifacts/`](../model_artifacts/README.md)에서 관리하고, 교차검증 규칙은 [`tests/`](../tests/README.md)와 협의합니다.
- Python과 C++의 동일 입력·가중치에 대한 출력값을 비교할 수 있도록 기준 데이터를 생성합니다.
- PyTorch는 학습 및 검증용이며 Cardputer에 이식하지 않습니다.
- 패키지 설치가 필요한 시점에 사용 버전과 재설치 방법을 기록합니다.
