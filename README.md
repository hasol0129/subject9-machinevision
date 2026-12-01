<div align="center">

# Rule-based Machine Vision Inspection

**OpenCV 규칙 기반 검사에서 시작해 OCR · 이상탐지 · Few-shot · MLOps를 거쳐 FastAPI 검사 서비스까지**

AI Vision 과정 교과 9 실습 코드 (10일 과정)

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Tesseract](https://img.shields.io/badge/Tesseract-OCR-3C8DBC?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=flat-square&logo=javascript&logoColor=black)

</div>

---

## 한눈에 보기

```mermaid
flowchart LR
    subgraph Rule["Day 01-05 · 규칙 기반"]
        A[ROI 설정] --> B[전처리<br/>CLAHE · Otsu]
        B --> C[Contour · 특징점<br/>ORB · SIFT · Homography]
        C --> D[Calibration<br/>규칙 고정]
    end
    subgraph Learn["Day 06-08 · 문자 · 이상"]
        E[OCR<br/>SN 13자리 검증]
        F[Anomaly Detection<br/>정상 기준 threshold]
        G[One / Few-shot<br/>Cut-Paste 결함 합성]
    end
    subgraph Ops["Day 09-10 · 운영"]
        H[버전 manifest<br/>재현성 감사]
        I[Drift 측정<br/>Hybrid 판정]
        J[FastAPI 서비스<br/>Web Dashboard]
    end
    Rule --> Learn --> Ops
```

| 검사 대상 | 방법 | 핵심 결과 |
|---|---|---|
| 병뚜껑 유무 | Morphology + Contour 면적 규칙 | 규칙 기반 OK/NG 판정, FastAPI 실시간 연결 |
| 로고 위치·변형 | Template / ORB / SIFT + Homography | 회전·이동·크기 변화에서 inlier 비율 0.97 이상 유지 |
| 제품 SN 문자 | Tesseract OCR + 정규식 + Expected SN 비교 | 검사 정확도 5/6 |
| 병 입구 결함 (MVTec bottle) | 정상 이미지 기준 차이 점수 | Accuracy 0.93, Recall 0.94 |
| 저데이터 결함 | One-shot / Few-shot prototype | Few-shot Accuracy 0.90, FP 0 |

---

## 일차별 구현

<details open>
<summary><b>Day 01 · 검사 문제 설계와 ROI</b></summary>

- 이미지·저장 영상·스마트폰 카메라에서 ROI 설정, 같은 ROI를 여러 장에 적용해 실패 조건 확인
- `src/00`~`08`
</details>

<details>
<summary><b>Day 02 · 검사 이미지 품질 개선</b></summary>

- 색공간, 밝기·대비, 감마, CLAHE, 필터, 샤프닝, Otsu 이진화 비교
- `src/09`~`17`
</details>

<details>
<summary><b>Day 03 · Morphology · Contour · 규칙 판정</b></summary>

- 병뚜껑 면적·중심 위치 특징값으로 OK/NG 규칙 작성, 배치 테스트
- 1~3일차 로직을 `cap_inspector.py`로 모듈화 → IP Webcam + FastAPI 실시간 검사 화면
- `src/18`~`22`, `src/cap_inspector.py`, `src/fastapi_cap_app.py`, `web/`
</details>

<details>
<summary><b>Day 04 · 객체 분리 · Template · 특징점 매칭</b></summary>

- GrabCut, MeanShift, Template Matching, ORB, SIFT, Homography
- 이동·회전·축소 조건에서 방법별 강건성 비교
- `src/24`~`31`
</details>

<details>
<summary><b>Day 05 · Calibration과 복합 규칙</b></summary>

- 로고 특징 측정 → 기준값 보정 → 규칙 고정(freeze) → Test 평가 · 실패 분석
- `src/33`~`38`, `src/day05_logo_features.py`
</details>

<details>
<summary><b>Day 06 · OCR 기반 제조 문자 검사</b></summary>

- SN 영역 ROI, 전처리 후보별 OCR 비교, OCR 규칙 고정
- 13자리 형식 검사 + Expected SN 비교 모듈, 배치 검사 · 평가
- 저대비·블러·기울기·반사 환경 변화 이미지 생성 후 Deskew 포함 스트레스 테스트
- `src/40`~`49`, `src/day06_ocr_utils.py`, `src/day06_ocr_validation.py`
</details>

<details>
<summary><b>Day 07 · Anomaly Detection (MVTec bottle)</b></summary>

- 정상 이미지만으로 기준 만들기 → validation 분포로 threshold 비교 · 고정 → Test 평가
- 결함 위치 heatmap, 밝기·회전·이동 등 환경 변화 챌린지
- `src/50`~`61`, `src/day07_anomaly_core.py`
</details>

<details>
<summary><b>Day 08 · Zero / One / Few-shot과 결함 생성</b></summary>

- 정상 1장 기준 One-shot, 소수 샘플 prototype 기반 Few-shot 비교
- Cut-Paste로 결함 이미지 합성 + metadata 기록
- `src/62`~`69`, `src/day08_feature_core.py`, `src/day08_cutpaste_core.py`
</details>

<details>
<summary><b>Day 09 · MLOps · 실험 관리 · Hybrid</b></summary>

- Git commit + 데이터셋 버전 manifest, Day08 결과 재현성 감사
- 변수 하나만 바꾼 실험 config(EXP-001/002) 실행·비교
- 조명 Drift 데이터 생성 · 측정, One/Few-shot Hybrid(OR/AND) 판정 비교
- `src/70`~`79`, `src/day09_hybrid_core.py`, `configs/day09/`
</details>

<details>
<summary><b>Day 10 · Machine Vision Service</b></summary>

- 검사 로직을 `service_core.py`로 분리하고 FastAPI로 노출 (`/api/health`, `/api/samples`, `/api/inspect`)
- 결과에 서비스·규칙 버전과 이력 기록, Core 단위 테스트 → API 테스트 순서로 검증
- 제품 선택 · 미리보기 · OK/NG · 검사 이력을 보여주는 Web Dashboard (여러 기기에서 접속)
- `day10_service/`, `src/80`~`82`, `configs/day10/`
</details>

---

## 결과

### 이상탐지 (Day 07 · MVTec bottle)

<p align="center">
  <img src="docs/day07_heatmap_overlay.jpg" width="40%" />
</p>

| Accuracy | Anomaly Precision | Anomaly Recall | FP | FN |
|---:|---:|---:|---:|---:|
| 0.928 | 0.967 | 0.937 | 2 | 4 |

유형별로 보면 `broken_large`, `contamination`은 전부 잡았고, 작은 깨짐(`broken_small`)이 0.82로 가장 약함.

### One / Few-shot · Hybrid (Day 08-09)

| 방법 | Accuracy | Precision | Recall | FP | FN |
|---|---:|---:|---:|---:|---:|
| One-shot | 0.85 | 0.889 | 0.80 | 1 | 2 |
| Few-shot | **0.90** | **1.000** | 0.80 | 0 | 2 |
| Hybrid (OR) | **0.90** | 0.900 | **0.90** | 1 | 1 |
| Hybrid (AND) | 0.85 | 1.000 | 0.70 | 0 | 3 |

놓치면 안 되는 검사면 OR(Recall 우선), 오검출이 비싼 검사면 Few-shot/AND(Precision 우선)를 고르는 근거가 됨.

### Drift (Day 09)

<p align="center">
  <img src="docs/day09_drift_preview.jpg" width="60%" />
  <br/><sub>왼쪽: 기준 조명 / 오른쪽: 어두워진 조명</sub>
</p>

| 조건 | 평균 밝기 | 평균 이상 점수 | 정상인데 이상으로 본 비율 |
|---|---:|---:|---:|
| 기준 | 137.7 | 0.052 | 10% |
| 조명 변화 | 89.3 | 0.113 | **100%** |

제품은 그대로인데 조명만 바뀌어도 고정 threshold 규칙이 전부 오검출함. 운영에서 입력 분포 모니터링이 왜 필요한지 확인한 실험.

### OCR · 규칙 기반 (Day 04-06)

| 실험 | 결과 |
|---|---|
| 특징점 매칭 (이동·회전15°·90% 축소) | SIFT + Homography inlier 비율 0.97~0.99, Template 점수는 0.45까지 떨어짐 |
| 로고 규칙 Test (Day 05) | NG Recall 1.00, OK를 NG로 본 FP 3건 → Accuracy 0.50, 기준값 재보정 필요 |
| SN OCR (Day 06) | OCR 완전 일치 4/6, 최종 OK/NG 판정 5/6 |

### 서비스 (Day 10)

```text
GET  /api/health   → {"status": "ok", "service": "Subject9 Machine Vision Service"}
GET  /api/samples  → 검사 가능한 제품 이미지 목록
POST /api/inspect  → OCR 결과, 형식/SN 일치 여부, OK/NG, 실패 이유, 버전
```

---

## 폴더 구조

```text
subject9_machinevision/
├── src/              # 00~82 단계별 실습 + 공통 모듈
├── day10_service/    # service_core, FastAPI, static(Web Dashboard)
├── configs/          # 일차별 고정 규칙 · 실험 설정 (json)
├── web/              # Day03 병뚜껑 실시간 검사 화면
├── docs/             # README 이미지
└── requirements.txt
```

## 실행

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
sudo apt install tesseract-ocr        # Day06 OCR

python src/00_check_env.py
uvicorn day10_service.api_main:app --host 0.0.0.0 --port 8000   # Day10 서비스
```

- `data/`, `samples/`, `outputs/`, `reports/`는 용량 문제로 레포에서 제외
- Day07~09 이미지: [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) bottle (CC BY-NC-SA 4.0)
