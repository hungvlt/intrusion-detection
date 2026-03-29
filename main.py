import cv2
import numpy as np
from collections import deque

# ===== CONFIG =====
CAMERA_INDEX = 0  # 0 = webcam mặc định
OUTPUT_FILE = "output.mp4"
FPS = 20
FRAME_SIZE = (640, 480)
MIN_AREA = 800
MAX_DIST = 50  # pixel – khoảng cách tối đa để ghép detection với object đang tracking
TRAJ_LEN = 30  # số điểm giữ lại trong quỹ đạo
HISTORY = 500
VAR_THRESH = 50
SAVE_OUTPUT = True  # True: lưu video output.mp4, False: không lưu file video
SHOW_WINDOW = True  # True: hiển thị cửa sổ nếu OpenCV có GUI support

# ===== CHECK OPENCV VERSION =====
IS_CV4 = cv2.__version__.startswith("4")

# ===== REALTIME INPUT (WEBCAM) =====
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    raise RuntimeError(f"Khong mo duoc camera index = {CAMERA_INDEX}")

print(f"Da mo webcam (index={CAMERA_INDEX})")

# ===== VIDEO WRITER =====
out = None
if SAVE_OUTPUT:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUTPUT_FILE, fourcc, FPS, FRAME_SIZE)
    if not out.isOpened():
        raise RuntimeError(f"Khong the tao VideoWriter: {OUTPUT_FILE}")

# ===== BACKGROUND SUBTRACTOR =====
fgbg = cv2.createBackgroundSubtractorMOG2(
    history=HISTORY, varThreshold=VAR_THRESH, detectShadows=True
)

# ===== ROI (Polygon – chính xác hơn hình chữ nhật) =====
roi_polygon = np.array([[200, 100], [500, 100], [550, 400], [180, 400]], dtype=np.int32)


def inside_roi(point):
    """Kiểm tra điểm (x, y) có nằm trong ROI polygon không."""
    return (
        cv2.pointPolygonTest(roi_polygon, (float(point[0]), float(point[1])), False)
        >= 0
    )


# ===== MORPHOLOGY KERNEL =====
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# ===== TRACKING STATE =====
objects = {}  # {oid: (cx, cy)}
trajectories = {}  # {oid: deque(maxlen=TRAJ_LEN)}
counted_ids = set()  # những object đã được đếm
intrusion_count = 0
object_id = 0

# ===== MAIN LOOP =====
while True:
    # --- Đọc frame từ webcam ---
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Khong doc duoc frame tu webcam. Ket thuc.")
        break

    # --- Resize ---
    frame = cv2.resize(frame, FRAME_SIZE)

    # --- Foreground mask ---
    fgmask = fgbg.apply(frame)
    if fgmask is None:
        print("Bo qua frame loi do fgmask rong")
        continue

    # --- Threshold để loại bỏ shadow (màu xám) ---
    _, fgmask = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)

    # --- Morphology: loại noise nhỏ, fill holes ---
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)  # bỏ noise nhỏ
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel)  # fill holes nhỏ

    # --- Tìm contours ---
    # OpenCV 4.x: cv2.findContours trả (contours, hierarchy)
    # OpenCV 3.x: cv2.findContours trả (image, contours, hierarchy)
    if IS_CV4:
        contours, _ = cv2.findContours(
            fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
    else:
        _, contours, _ = cv2.findContours(
            fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

    # --- Tạo danh sách detections ---
    detections = []
    for cnt in contours:
        if cv2.contourArea(cnt) < MIN_AREA:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        cx = x + w // 2
        cy = y + h // 2
        detections.append((cx, cy, x, y, w, h))

    # --- Matching: ghép detections với objects đang tracking ---
    new_objects = {}  # reset mỗi frame
    used_dets = set()  # tracking detection nào đã được ghép
    used_objs = set()  # tracking object cũ nào đã được match

    for i, (cx, cy, x, y, w, h) in enumerate(detections):
        best_oid = None
        best_dist = float("inf")

        for oid, (px, py) in objects.items():
            if oid in used_objs:
                continue
            dist = np.sqrt((cx - px) ** 2 + (cy - py) ** 2)
            if dist < MAX_DIST and dist < best_dist:
                best_dist = dist
                best_oid = oid

        if best_oid is not None:
            new_objects[best_oid] = (cx, cy)
            used_dets.add(i)
            used_objs.add(best_oid)
            trajectories[best_oid].append((cx, cy))
        else:
            # Object mới
            new_objects[object_id] = (cx, cy)
            used_dets.add(i)
            trajectories[object_id] = deque(maxlen=TRAJ_LEN)
            trajectories[object_id].append((cx, cy))
            object_id += 1

    objects = new_objects

    # --- Vẽ objects & trajectory ---
    for oid, (cx, cy) in objects.items():
        # Vẽ bounding box
        for i, (dcx, dcy, dx, dy, dw, dh) in enumerate(detections):
            if (cx, cy) == (dcx, dcy):
                cv2.rectangle(frame, (dx, dy), (dx + dw, dy + dh), (0, 255, 0), 2)
                break

        # Vẽ trajectory
        if oid in trajectories and len(trajectories[oid]) > 1:
            pts = np.array(trajectories[oid], dtype=np.int32)
            for k in range(len(pts) - 1):
                cv2.line(frame, tuple(pts[k]), tuple(pts[k + 1]), (255, 0, 0), 2)

        # Vẽ tâm & nhãn ID
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
        cv2.putText(
            frame,
            f"ID {oid}",
            (cx, cy - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

        # --- Đếm intrusion (chỉ đếm 1 lần cho mỗi object) ---
        if inside_roi((cx, cy)) and oid not in counted_ids:
            counted_ids.add(oid)
            intrusion_count += 1
            cv2.putText(
                frame,
                "INTRUSION!",
                (cx - 30, cy - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

    # --- Vẽ ROI ---
    cv2.polylines(frame, [roi_polygon], True, (0, 255, 255), 2)

    # --- Thông tin trên frame ---
    cv2.putText(
        frame,
        f"Intrusions: {intrusion_count}",
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        f"Tracking: {len(objects)} objects",
        (10, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (200, 200, 200),
        2,
    )

    # --- Hien thi (neu co GUI support) ---
    if SHOW_WINDOW:
        try:
            cv2.imshow("Frame", frame)
            cv2.imshow("Mask", fgmask)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                print("Da nhan ESC - thoat.")
                break
        except cv2.error:
            # opencv-python-headless: khong ho tro imshow
            pass

    # --- Ghi video ---
    if out is not None:
        out.write(frame)

# ===== CLEANUP =====
cap.release()
if out is not None:
    out.release()
try:
    cv2.destroyAllWindows()
except cv2.error:
    pass

if SAVE_OUTPUT:
    print(f"Hoan tat. Video da luu: {OUTPUT_FILE}")
print(f"Tong intrusion: {intrusion_count}")
