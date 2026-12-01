<div align="center">

# Subject 9 · 규칙 기반 머신비전 검사

OpenCV 규칙 기반 검사에서 시작해 OCR · 이상탐지 · Few-shot · MLOps를 거쳐 FastAPI 검사 서비스까지 만든 실습

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Tesseract](https://img.shields.io/badge/Tesseract-OCR-3C8DBC?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)

</div>

---

## 1. 개요

| 항목 | 내용 |
|---|---|
| 과정 | AI Vision 과정 교과 9 · 10일 |
| 목표 | 제조 검사 문제를 규칙 → 문자 인식 → 이상탐지 → 저데이터 순으로 풀고, 실험 관리와 서비스 형태로 마무리하기 |
| 데이터 | 병뚜껑 · 로고 촬영 이미지, 제품 SN 라벨 이미지, MVTec AD `bottle` |
| 핵심 결과 | 이상탐지 Accuracy 0.93 · Recall 0.94, Few-shot Accuracy 0.90 · FP 0, FastAPI 검사 API 테스트 통과 |

---

## 2. 아키텍처 · 파이프라인

### 시스템 구성 (Day 10 검사 서비스)

```mermaid
flowchart LR
    subgraph Client["Client"]
        A1[PC 브라우저]
        A2[스마트폰 브라우저]
        A3[82_day10_test_api.py]
    end
    subgraph API["day10_service/api_main.py · FastAPI"]
        B1[GET /api/health]
        B2[GET /api/samples]
        B3[POST /api/inspect]
        B4[static/ Web Dashboard]
    end
    subgraph Core["service_core.py"]
        C1[이미지 로드 · ROI]
        C2[OCR 전처리 · Tesseract]
        C3[SN 형식 · 기대값 검증]
        C4[결과 + 버전 + 이력]
    end
    subgraph Config["설정 · 기록"]
        D1[configs/day06_ocr_rules.json<br/>Frozen Rule]
        D2[configs/day10/service_config.json]
        D3[reports/day10/service_history.json]
    end
    A1 & A2 --> B4
    A1 & A2 & A3 --> B1 & B2 & B3
    B3 --> C1 --> C2 --> C3 --> C4
    D1 & D2 --> Core
    C4 --> D3
```

### 10일 전체 흐름

```mermaid
flowchart LR
    subgraph R["Day 01-05 · 규칙 기반"]
        A[ROI] --> B[전처리<br/>CLAHE · Otsu]
        B --> C[Contour · 특징점<br/>ORB · SIFT · Homography]
        C --> D[Calibration<br/>규칙 고정]
    end
    subgraph L["Day 06-08 · 문자 · 이상"]
        E[OCR<br/>SN 13자리]
        F[Anomaly<br/>정상 기준 threshold]
        G[One · Few-shot<br/>Cut-Paste 결함 합성]
    end
    subgraph O["Day 09-10 · 운영"]
        H[버전 manifest<br/>재현성 감사]
        I[Drift · Hybrid]
        J[FastAPI 서비스]
    end
    R --> L --> O
```

---

## 3. 기술 스택

| 분류 | 기술 | 사용한 곳 |
|---|---|---|
| 영상 처리 | OpenCV | ROI, 전처리, Morphology, Contour, GrabCut, Template · ORB · SIFT · Homography |
| 문자 인식 | Tesseract (pytesseract) | 제품 SN OCR, 전처리 후보 비교 |
| 특징 추출 | PyTorch, torchvision | 이상탐지 · Few-shot용 이미지 특징 |
| 데이터 · 실험 | NumPy, pandas, JSON config | 지표 계산, 실험 로그, 버전 manifest |
| 서비스 | FastAPI, Uvicorn, httpx | 검사 API, API 테스트 |
| 프론트 | HTML, CSS, JavaScript | 검사 Web Dashboard |

---

## 4. 일차별 구현

| Day | 주제 | 핵심 구현 | 코드 |
|---|---|---|---|
| 01 | 검사 문제 설계 · ROI | 이미지 · 영상 · 스마트폰 카메라 ROI, 같은 ROI 반복 적용으로 실패 조건 확인 | `src/00`~`08` |
| 02 | 이미지 품질 개선 | 색공간, 밝기·대비, 감마, CLAHE, 필터, 샤프닝, Otsu 비교 | `src/09`~`17` |
| 03 | Morphology · Contour | 병뚜껑 면적 · 중심 규칙, 배치 테스트, IP Webcam + FastAPI 실시간 검사 | `src/18`~`22`, `cap_inspector.py`, `fastapi_cap_app.py`, `web/` |
| 04 | 객체 분리 · 매칭 | GrabCut, MeanShift, Template, ORB, SIFT, Homography, 조건별 강건성 비교 | `src/24`~`31` |
| 05 | Calibration · 복합 규칙 | 로고 특징 측정 → 기준 보정 → 규칙 고정 → Test 평가 | `src/33`~`38`, `day05_logo_features.py` |
| 06 | OCR 문자 검사 | SN ROI, 전처리별 OCR 비교, 형식 · 기대값 검증, 환경 변화 스트레스 테스트 | `src/40`~`49`, `day06_ocr_utils.py`, `day06_ocr_validation.py` |
| 07 | Anomaly Detection | 정상 기준 점수, threshold 비교 · 고정, heatmap, 환경 변화 챌린지 | `src/50`~`61`, `day07_anomaly_core.py` |
| 08 | One · Few-shot | 정상 1장 One-shot, prototype Few-shot, Cut-Paste 결함 합성 | `src/62`~`69`, `day08_feature_core.py`, `day08_cutpaste_core.py` |
| 09 | MLOps · Hybrid | 버전 manifest, 재현성 감사, 단일 변수 실험, 조명 Drift, Hybrid OR · AND | `src/70`~`79`, `day09_hybrid_core.py`, `configs/day09/` |
| 10 | 검사 서비스 | service_core 분리, FastAPI API, Web Dashboard, Core → API 순서 테스트 | `day10_service/`, `src/80`~`82`, `configs/day10/` |

---

## 5. 주요 결과

### 이상탐지 (Day 07 · MVTec bottle)

<p align="center">
  <img src="docs/day07_heatmap_overlay.jpg" width="38%" />
</p>

| Accuracy | Anomaly Precision | Anomaly Recall | FP | FN |
|---:|---:|---:|---:|---:|
| 0.928 | 0.967 | 0.937 | 2 | 4 |

`broken_large`, `contamination`은 전부 잡았고 작은 깨짐(`broken_small`)이 0.82로 가장 약함.

### One · Few-shot · Hybrid (Day 08-09)

| 방법 | Accuracy | Precision | Recall | FP | FN |
|---|---:|---:|---:|---:|---:|
| One-shot | 0.85 | 0.889 | 0.80 | 1 | 2 |
| Few-shot | **0.90** | **1.000** | 0.80 | 0 | 2 |
| Hybrid (OR) | **0.90** | 0.900 | **0.90** | 1 | 1 |
| Hybrid (AND) | 0.85 | 1.000 | 0.70 | 0 | 3 |

### Drift (Day 09)

<p align="center">
  <img src="docs/day09_drift_preview.jpg" width="60%" />
  <br/><sub>왼쪽: 기준 조명 / 오른쪽: 어두워진 조명</sub>
</p>

| 조건 | 평균 밝기 | 평균 이상 점수 | 정상을 이상으로 본 비율 |
|---|---:|---:|---:|
| 기준 | 137.7 | 0.052 | 10% |
| 조명 변화 | 89.3 | 0.113 | **100%** |

### 규칙 · OCR (Day 04-06)

| 실험 | 결과 |
|---|---|
| 특징점 매칭 (이동 · 회전 15° · 90% 축소) | SIFT + Homography inlier 비율 0.97~0.99 유지, Template 점수는 0.45까지 하락 |
| 로고 규칙 Test (Day 05) | NG Recall 1.00, OK를 NG로 본 FP 3건 → Accuracy 0.50 |
| SN OCR (Day 06) | OCR 완전 일치 4/6, 최종 OK/NG 판정 5/6 |

### 서비스 API (Day 10)

| Endpoint | 역할 |
|---|---|
| `GET /api/health` | 서비스 상태 확인 |
| `GET /api/samples` | 검사 가능한 제품 이미지 목록 |
| `POST /api/inspect` | OCR 결과, 형식 · SN 일치 여부, OK/NG, 실패 이유, 서비스 · 규칙 버전 반환 |

---

## 6. 배운 점 · 한계

| 관찰 | 원인 | 다음 단계 |
|---|---|---|
| Template 매칭이 이동 · 회전에 약함 | 픽셀 단위 비교라 위치 · 각도 변화에 바로 점수 하락 | 특징점 + Homography로 대체 |
| Day05 로고 규칙 FP 3건 | Calibration 샘플이 적어 기준이 보수적으로 잡힘 | Day09 EXP-002로 `inlier_ratio_min` 한 변수만 바꿔 비교 |
| 조명만 바뀌어도 오검출 100% | 고정 threshold가 입력 분포 변화에 무방비 | 밝기 등 입력 통계 모니터링, 재보정 기준 마련 |
| Few-shot과 OR 결합의 trade-off | Precision과 Recall이 서로 반대로 움직임 | 놓치면 안 되는 검사는 OR, 오검출 비용이 크면 AND |
| 서비스에서 규칙을 다시 만들지 않음 | Day06 Frozen Rule을 그대로 불러와 버전 기록 | 결과마다 서비스 · 규칙 버전을 남겨 재현성 확보 |

---

## 7. 폴더 구조

```text
subject9_machinevision/
├── src/              # 00~82 단계별 실습 + 공통 모듈
├── day10_service/    # service_core · FastAPI · static(Web Dashboard)
├── configs/          # 일차별 고정 규칙 · 실험 설정 (json)
├── web/              # Day03 병뚜껑 실시간 검사 화면
├── docs/             # README 이미지
└── requirements.txt
```

## 8. 실행 방법

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
sudo apt install tesseract-ocr

python src/00_check_env.py
uvicorn day10_service.api_main:app --host 0.0.0.0 --port 8000   # http://<ip>:8000
python src/82_day10_test_api.py                                  # API 테스트
```

## 9. 데이터 · 출처

- `data/`, `samples/`, `outputs/`, `reports/`는 용량 문제로 레포에서 제외
- Day 07~09 이미지: [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) `bottle` (CC BY-NC-SA 4.0)
