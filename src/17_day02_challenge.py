
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------
# 1. 경로 설정
# --------------------------------------------------

image_path = Path("samples/day02/challenge.jpg")

output_dir = Path("outputs/day02/challenge")
output_dir.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. 이미지 불러오기
# --------------------------------------------------

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(
        f"이미지를 읽지 못했습니다: {image_path}"
    )


# --------------------------------------------------
# 3. 핑크색 뚜껑 추출
# --------------------------------------------------

hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# 핑크색 범위
lower_pink = np.array([145, 35, 80], dtype=np.uint8)
upper_pink = np.array([179, 255, 255], dtype=np.uint8)

mask = cv2.inRange(hsv, lower_pink, upper_pink)


# --------------------------------------------------
# 4. 작은 구멍과 끊어진 영역 보완
# --------------------------------------------------

kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE,
    (11, 11),
)

mask = cv2.morphologyEx(
    mask,
    cv2.MORPH_CLOSE,
    kernel,
    iterations=2,
)


# --------------------------------------------------
# 5. 뚜껑 후보 중 가장 큰 영역 선택
# --------------------------------------------------

contours, _ = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE,
)

clean_mask = np.zeros_like(mask)

if contours:
    largest_contour = max(
        contours,
        key=cv2.contourArea,
    )

    cv2.drawContours(
        clean_mask,
        [largest_contour],
        -1,
        255,
        thickness=cv2.FILLED,
    )

else:
    raise RuntimeError(
        "핑크색 영역을 찾지 못했습니다. HSV 범위를 조정하세요."
    )


# --------------------------------------------------
# 6. 결과 저장
# --------------------------------------------------

# 흰색 = 뚜껑 후보, 검은색 = 배경
cv2.imwrite(
    str(output_dir / "challenge_pink_mask.png"),
    clean_mask,
)

# 원본 색상에서 뚜껑 영역만 남긴 결과
result_color = cv2.bitwise_and(
    image,
    image,
    mask=clean_mask,
)

cv2.imwrite(
    str(output_dir / "challenge_result.jpg"),
    result_color,
)


# --------------------------------------------------
# 7. Otsu 비교 결과 저장
# --------------------------------------------------

gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY,
)

_, original_otsu = cv2.threshold(
    gray,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU,
)

# 최종 마스크는 이미 흑백이므로 그대로 저장
cv2.imwrite(
    str(output_dir / "challenge_original_otsu.jpg"),
    original_otsu,
)

cv2.imwrite(
    str(output_dir / "challenge_result_otsu.jpg"),
    clean_mask,
)


# --------------------------------------------------
# 8. 실행 결과
# --------------------------------------------------

print("입력:", image_path)
print("결과 폴더:", output_dir)
print("마스크:", output_dir / "challenge_pink_mask.png")
print("Challenge 완료")
