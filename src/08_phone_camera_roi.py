from pathlib import Path
import cv2


stream_url = 'http://192.168.219.115:8080/video'  # 본인 폰 주소로 바꾸기

output_dir = Path('outputs/live_roi')
output_dir.mkdir(parents=True, exist_ok=True)

drawing = False
start_x = 0
start_y = 0
end_x = 0
end_y = 0
roi_selected = False


def mouse_callback(event, x, y, flags, param):
    global drawing, start_x, start_y, end_x, end_y, roi_selected

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_x, start_y = x, y
        end_x, end_y = x, y
        roi_selected = False

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        end_x, end_y = x, y

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        end_x, end_y = x, y
        roi_selected = True
        print('ROI 선택:', start_x, start_y, end_x, end_y)


cap = cv2.VideoCapture(stream_url)

if not cap.isOpened():
    raise RuntimeError('스마트폰 영상을 열 수 없습니다.')

window_name = 'Phone Camera'
cv2.namedWindow(window_name)
cv2.setMouseCallback(window_name, mouse_callback)

print('마우스 드래그 : ROI 선택')
print('r            : ROI 다시 선택')
print('1            : 뚜껑 있음 저장')
print('2            : 뚜껑 없음 저장')
print('q / ESC      : 종료')

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print('Frame을 읽을 수 없습니다.')
            break

        preview = frame.copy()

        if drawing:
            cv2.rectangle(preview, (start_x, start_y), (end_x, end_y), (0, 255, 255), 2)

        if roi_selected:
            x1 = min(start_x, end_x)
            y1 = min(start_y, end_y)
            x2 = max(start_x, end_x)
            y2 = max(start_y, end_y)

            cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(preview, 'CAP ROI', (x1, max(30, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            roi = frame[y1:y2, x1:x2]

            if roi.size > 0:
                cv2.imshow('Cap ROI', roi)

        cv2.imshow(window_name, preview)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:
            print('프로그램을 종료합니다.')
            break

        elif key == ord('r'):
            roi_selected = False
            print('ROI를 다시 선택하세요.')
            try:
                cv2.destroyWindow('Cap ROI')
            except cv2.error:
                pass

        elif key == ord('1') and roi_selected:
            output_path = output_dir / 'cap_on.jpg'
            cv2.imwrite(str(output_path), roi)
            print('병뚜껑 있음 저장:', output_path)

        elif key == ord('2') and roi_selected:
            output_path = output_dir / 'cap_off.jpg'
            cv2.imwrite(str(output_path), roi)
            print('병뚜껑 없음 저장:', output_path)

        try:
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print('창이 닫혀 프로그램을 종료합니다.')
                break
        except cv2.error:
            break

except KeyboardInterrupt:
    print('Ctrl + C가 입력되었습니다.')

finally:
    cap.release()
    cv2.destroyAllWindows()
    print('카메라 연결을 종료했습니다.')