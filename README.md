# Subject 9 · 규칙 기반 머신비전 검사

AI Vision 과정 교과 9 실습 코드.
OpenCV로 ROI 설정 → 전처리 → Contour/특징점 기반 규칙 판정 → OCR·이상탐지·Few-shot까지 단계별로 구현하고, 병뚜껑 검사를 FastAPI 실시간 웹 화면으로 연결.
데이터·결과 이미지는 용량 문제로 제외.

## 구성
| Day | 내용 | 코드 |
|---|---|---|
| 01 | 검사 문제 설계, 이미지·영상·폰 카메라 ROI | `src/00`~`08` |
| 02 | 색공간, 밝기·감마·CLAHE, 필터·샤프닝, Otsu 이진화 | `src/09`~`17` |
| 03 | Morphology, Contour 측정, 병뚜껑 규칙 판정 + FastAPI 실시간 검사 | `src/18`~`22`, `cap_inspector.py`, `fastapi_cap_app.py`, `web/` |
| 04 | GrabCut, MeanShift, Template/ORB/SIFT 매칭, Homography | `src/24`~`30` |
| 05 | 로고 특징 측정 → 기준값 보정 → 규칙 고정 → 테스트 평가 | `src/33`~`38`, `day05_logo_features.py` |
| 06 | 텍스트 ROI 전처리 비교, OCR 규칙 고정, 배치 OCR | `src/40`~`45`, `day06_ocr_utils.py` |
| 07 | 정상 기준 기반 이상탐지, threshold 비교·고정, 미니 챌린지 | `src/50`~`56`, `src/61`, `day07_anomaly_core.py` |
| 08 | 저데이터 환경 One-shot / Few-shot prototype 검사 | `src/62`~`67`, `day08_feature_core.py` |

## Stack
Python · OpenCV · NumPy · FastAPI · OCR

## 실행
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/00_check_env.py
```
