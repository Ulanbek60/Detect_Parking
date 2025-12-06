import cv2
import numpy as np

points = []
polygons = []

def mouse_callback(event, x, y, flags, param):
    global points

    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"Point added: {(x, y)}")

    elif event == cv2.EVENT_RBUTTONDOWN:
        if points:
            print("Polygon canceled.")
            points = []

# === SET YOUR VIDEO AND FRAME ===
VIDEO_PATH = "parking2.mp4"
FRAME_NUMBER = 100
TARGET_WIDTH = 1280
TARGET_HEIGHT = 720
# =================================

cap = cv2.VideoCapture(VIDEO_PATH)

cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_NUMBER)
ret, img = cap.read()
cap.release()

if not ret:
    print("Не смог вытащить кадр из видео")
    exit()

# РЕСАЙЗ ДО 1280x720
img = cv2.resize(img, (TARGET_WIDTH, TARGET_HEIGHT))

clone = img.copy()

cv2.namedWindow("Polygon Editor")
cv2.setMouseCallback("Polygon Editor", mouse_callback)

print("Left click = add point")
print("Right click = cancel polygon")
print("ENTER = save polygon")
print("Q = quit")

while True:
    display = clone.copy()

    if points:
        # draw points
        for p in points:
            cv2.circle(display, p, 4, (0, 255, 255), -1)

        # draw connecting lines
        for i in range(len(points) - 1):
            cv2.line(display, points[i], points[i+1], (0, 255, 255), 2)

    cv2.imshow("Polygon Editor", display)

    key = cv2.waitKey(1) & 0xFF

    if key == 13:  # ENTER
        if len(points) >= 3:
            polygons.append(points.copy())
            print("Polygon saved:", points)

            cv2.polylines(clone, [np.array(points, np.int32)], True, (0, 255, 0), 2)
        else:
            print("Not enough points to make polygon")

        points = []

    if key == ord('q'):
        break

cv2.destroyAllWindows()

print("\n=== FINAL POLYGONS (copy to your code) ===")
for poly in polygons:
    print(poly)
