<p align="center">
  <img src="assets/header.svg" width="100%" alt="Inspect. Measure. Decide. · Subject 9 Machine Vision Inspection"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/SUBJECT%209-MACHINE%20VISION-111827?style=for-the-badge&labelColor=111827&color=ea580c"/>
  <img src="https://img.shields.io/badge/DAYS-10-111827?style=for-the-badge&labelColor=111827&color=16a34a"/>
  <img src="https://img.shields.io/badge/SERVICE-FastAPI-111827?style=for-the-badge&labelColor=111827&color=6b7280"/>
</p>

---

## 1. Overview

제조 라인의 비전 검사를 **규칙 → 문자 인식 → 이상탐지 → 저데이터 → 운영** 순서로 하나씩 풀어간 10일 실습이에요.

처음엔 OpenCV로 ROI를 잡고 면적 · 위치 규칙으로 병뚜껑 OK/NG를 판정했어요. 그 다음 로고 매칭 · 기준 보정, 제품 일련번호 OCR, 병 입구 결함 이상탐지, 샘플이 몇 장 없을 때의 One · Few-shot을 거쳐, 마지막엔 실험을 버전으로 관리하고 FastAPI 검사 서비스로 묶었어요.

| 검사 대상 | 방법 | 결과 |
|---|---|---|
| 병뚜껑 유무 | Morphology + Contour 면적 · 중심 규칙 | 규칙 판정 + IP Webcam 실시간 화면 |
| 로고 위치 · 변형 | Template · ORB · SIFT + Homography | 회전 · 이동 · 축소에도 inlier 0.97 이상 |
| 제품 SN 13자리 | Tesseract OCR + 형식 · 기대값 검증 | 최종 판정 5 / 6 |
| 병 입구 결함 | 정상 기준 차이 점수 (MVTec bottle) | Accuracy 0.93 · Recall 0.94 |
| 저데이터 결함 | One-shot · Few-shot prototype | Few-shot 0.90 · 오검출 0 |

---

## 2. Stack

<table>
  <tr>
    <td width="140"><b>VISION</b></td>
    <td><img src="https://skillicons.dev/icons?i=opencv,pytorch&theme=light" height="40"/> &nbsp;
      <img src="https://img.shields.io/badge/Tesseract-OCR-3C8DBC?style=flat-square" height="26"/></td>
    <td>ROI · 전처리 · Contour · 특징점 매칭은 OpenCV, OCR은 Tesseract, 이상탐지 · Few-shot 특징은 torchvision</td>
  </tr>
  <tr>
    <td><b>DATA · MLOPS</b></td>
    <td><img src="https://skillicons.dev/icons?i=py&theme=light" height="40"/> &nbsp;
      <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" height="26"/>
      <img src="https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white" height="26"/>
      <img src="https://img.shields.io/badge/JSON%20config-111827?style=flat-square" height="26"/></td>
    <td>지표 계산 · 실험 로그 · 버전 manifest · 단일 변수 실험 config</td>
  </tr>
  <tr>
    <td><b>SERVICE</b></td>
    <td><img src="https://skillicons.dev/icons?i=fastapi,html,css,js&theme=light" height="40"/></td>
    <td>FastAPI 검사 API · httpx 테스트 · 다중 기기 Web Dashboard</td>
  </tr>
</table>

---

## 3. Architecture

<p align="center"><img src="assets/architecture.svg" width="100%" alt="Day10 service architecture"/></p>

| # | 구성 | 역할 |
|:-:|---|---|
| 01 | Client | PC · 스마트폰 브라우저의 Web Dashboard, `82_day10_test_api.py` |
| 02 | `api_main.py` | 요청을 받아 Core에 넘기는 얇은 FastAPI 레이어 |
| 03 | `service_core.py` | ROI → OCR 전처리 → Tesseract → 형식 · 기대값 비교 → OK / NG |
| 04 | `configs/` | Day06에 고정(Frozen)한 OCR 규칙을 그대로 사용, 서비스에서 규칙을 다시 만들지 않음 |
| 05 | `reports/day10/` | 결과마다 `service_version` · `rule_version` · 이력 기록 |

<details>
<summary><b>Mermaid 버전</b></summary>

```mermaid
flowchart LR
    A[Browser · Phone] --> B[api_main.py<br/>FastAPI]
    T[82_day10_test_api.py] --> B
    B --> C[service_core.py<br/>inspect_sample]
    R[(day06_ocr_rules.json<br/>Frozen)] --> C
    C --> H[(service_history.json)]
    C --> B
```
</details>

---

## 4. Pipeline

<p align="center"><img src="assets/pipeline.svg" width="100%" alt="10-day pipeline"/></p>

| Day | 주제 | 구현 | 코드 |
|:-:|---|---|---|
| 01 | 검사 문제 설계 · ROI | 이미지 · 영상 · 스마트폰 카메라 ROI, 같은 ROI 반복 적용으로 실패 조건 확인 | `src/00`~`08` |
| 02 | 이미지 품질 개선 | 색공간, 밝기 · 대비, 감마, CLAHE, 필터, 샤프닝, Otsu | `src/09`~`17` |
| 03 | Morphology · Contour | 병뚜껑 면적 · 중심 규칙, 배치 테스트, IP Webcam + FastAPI 실시간 검사 | `src/18`~`22` · `cap_inspector.py` · `web/` |
| 04 | 객체 분리 · 매칭 | GrabCut, MeanShift, Template, ORB, SIFT, Homography, 조건별 비교 | `src/24`~`31` |
| 05 | Calibration | 로고 특징 측정 → 기준 보정 → 규칙 고정 → Test 평가 | `src/33`~`38` |
| 06 | OCR 문자 검사 | SN ROI, 전처리별 OCR 비교, 형식 · 기대값 검증, 환경 변화 스트레스 테스트 | `src/40`~`49` |
| 07 | Anomaly Detection | 정상 기준 점수, threshold 비교 · 고정, heatmap, 환경 변화 챌린지 | `src/50`~`61` |
| 08 | One · Few-shot | 정상 1장 One-shot, prototype Few-shot, Cut-Paste 결함 합성 | `src/62`~`69` |
| 09 | MLOps · Hybrid | 버전 manifest, 재현성 감사, 단일 변수 실험, 조명 Drift, Hybrid OR · AND | `src/70`~`79` |
| 10 | Inspection Service | service_core 분리, FastAPI API, Web Dashboard, Core → API 테스트 | `day10_service/` · `src/80`~`82` |

---

## 5. Results

### 5-1 · Rule-based (Day 03 · 04)

<table>
  <tr>
    <td align="center" width="25%"><img src="docs/day03_cap_on.jpg" width="100%"/><br/><sub><b>OK</b> · cap_on</sub></td>
    <td align="center" width="25%"><img src="docs/day03_cap_off.jpg" width="100%"/><br/><sub><b>NG</b> · NG_CAP_AREA (0.290)</sub></td>
    <td align="center" width="50%"><img src="docs/day04_homography_rot15.jpg" width="100%"/><br/><sub>15° 회전에도 SIFT + Homography로 로고 위치 복원 · inlier 447 / 459</sub></td>
  </tr>
</table>

| 조건 | Template 점수 | ORB match | SIFT match | Inlier ratio |
|---|:-:|:-:|:-:|:-:|
| normal | 0.9997 | 276 | 615 | 0.989 |
| shift | 0.4534 | 245 | 596 | 0.995 |
| rot 15° | 0.4750 | 232 | 458 | 0.974 |
| scale 90% | 0.6240 | 156 | 413 | 0.976 |

Template은 위치만 바뀌어도 점수가 0.45까지 떨어지지만, 특징점 + Homography는 모든 조건에서 0.97 이상을 유지했어요.

### 5-2 · OCR (Day 06)

| OCR 완전 일치 | 형식 통과 | 최종 판정 정확도 |
|:-:|:-:|:-:|
| 4 / 6 | 5 / 6 | **5 / 6** |

### 5-3 · Anomaly (Day 07 · MVTec bottle)

<p align="center"><img src="docs/day07_heatmap_overlay.jpg" width="34%"/></p>

| Accuracy | Precision | Recall | FP | FN |
|:-:|:-:|:-:|:-:|:-:|
| 0.928 | 0.967 | 0.937 | 2 | 4 |

`broken_large` · `contamination`은 전부 잡고, 작은 깨짐 `broken_small`이 0.82로 가장 약했어요.

### 5-4 · Low-data & Hybrid (Day 08 · 09)

| 방법 | Accuracy | Precision | Recall | FP | FN |
|---|:-:|:-:|:-:|:-:|:-:|
| One-shot | 0.85 | 0.889 | 0.80 | 1 | 2 |
| Few-shot | **0.90** | **1.000** | 0.80 | 0 | 2 |
| Hybrid OR | **0.90** | 0.900 | **0.90** | 1 | 1 |
| Hybrid AND | 0.85 | 1.000 | 0.70 | 0 | 3 |

### 5-5 · Drift (Day 09)

<p align="center"><img src="docs/day09_drift_preview.jpg" width="58%"/><br/><sub>왼쪽 기준 조명 · 오른쪽 어두워진 조명</sub></p>

| 조건 | 평균 밝기 | 평균 이상 점수 | 정상을 이상으로 본 비율 |
|---|:-:|:-:|:-:|
| 기준 | 137.7 | 0.052 | 10% |
| 조명 변화 | 89.3 | 0.113 | **100%** |

### 5-6 · Inspection Service (Day 10)

<p align="center"><img src="docs/day10_dashboard.png" width="92%"/></p>

| Endpoint | 역할 |
|---|---|
| `GET /api/health` | 서비스 상태 |
| `GET /api/samples` | 검사 가능한 제품 이미지 목록 |
| `POST /api/inspect` | OCR 결과 · 형식 / 기대값 일치 · OK / NG · 이유 · 버전 |
| `GET /api/latest` · `/api/history` · `/api/stats` | 최근 결과 · 이력 · 통계 |

---

## 6. Troubleshooting & Lessons

| 관찰 | 원인 | 대응 |
|---|---|---|
| Template 매칭이 이동 · 회전에 약함 | 픽셀 단위 비교라 위치 · 각도 변화에 바로 하락 | 특징점 + Homography로 전환 |
| Day05 로고 규칙 FP 3건 (acc 0.50) | Calibration 샘플이 적어 기준이 보수적 | Day09에서 `inlier_ratio_min` 한 변수만 바꿔 EXP-001/002 비교 |
| 조명만 바뀌어도 오검출 100% | 고정 threshold가 입력 분포 변화에 무방비 | 입력 통계 모니터링 · 재보정 기준 필요 |
| Precision과 Recall이 반대로 움직임 | Few-shot / Hybrid 결합 방식 차이 | 놓치면 안 되면 OR, 오검출 비용이 크면 AND |
| 서비스에서 규칙을 다시 만들면 재현이 깨짐 | 버전 없이 수정하면 결과를 추적할 수 없음 | Frozen Rule을 불러오고 결과마다 버전 기록 |

---

## 7. Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
sudo apt install tesseract-ocr

python src/00_check_env.py
uvicorn day10_service.api_main:app --host 0.0.0.0 --port 8000   # http://<ip>:8000
python src/82_day10_test_api.py
```

```text
subject9_machinevision/
├── src/              00~82 단계별 실습 + 공통 모듈
├── day10_service/    service_core · api_main · static(Web Dashboard)
├── configs/          일차별 고정 규칙 · 실험 설정
├── web/              Day03 병뚜껑 실시간 검사 화면
├── assets/           header · architecture · pipeline
├── docs/             결과 이미지
└── requirements.txt
```

<sub>`data/` · `samples/` · `outputs/` · `reports/`는 용량 문제로 제외 · Day 07~09 이미지: [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) bottle (CC BY-NC-SA 4.0)</sub>
