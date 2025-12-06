import cv2
import numpy as np
from ultralytics import YOLO
from shapely.geometry import Polygon, box

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture("parking2.mp4")

# Парковочные зоны
parking_places = [
    [(154, 154), (213, 173), (170, 296), (104, 280), (147, 156)],
    [(258, 95), (343, 137), (264, 262), (191, 236), (257, 101)],
    [(358, 104), (433, 152), (363, 283), (281, 242), (349, 111)],
    [(455, 103), (537, 129), (465, 255), (391, 223), (453, 108)],
    [(555, 120), (614, 160), (540, 277), (461, 253), (552, 120)],
    [(643, 121), (703, 168), (642, 266), (573, 226), (638, 119)],
    [(717, 129), (787, 182), (709, 301), (641, 265), (715, 134)],
    [(814, 126), (894, 177), (798, 319), (720, 298), (810, 142)],
    [(224, 466), (299, 617), (366, 590), (299, 443), (221, 458)],
    [(818, 309), (878, 337), (977, 176), (915, 126), (817, 301)],
    [(972, 132), (1056, 184), (958, 343), (875, 314), (971, 135)],
    [(757, 484), (841, 646), (902, 620), (834, 479), (761, 482)],
    [(667, 482), (745, 635), (817, 606), (750, 468), (672, 483)],
    [(576, 473), (658, 641), (726, 612), (657, 462), (577, 471)],
    [(513, 482), (570, 635), (643, 604), (643, 604), (574, 465), (508, 477)],
    [(396, 466), (487, 626), (548, 595), (484, 447), (401, 466)],
    [(307, 462), (396, 620), (460, 595), (387, 447), (317, 457)],

]

# Цвета для зон
parking_colors = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
]

parking_polygons = [Polygon(p) for p in parking_places]

vehicle_classes = [2, 5, 7]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1280, 720))
    results = model(frame, conf=0.1)

    detected_boxes = []

    for box_data in results[0].boxes:
        cls = int(box_data.cls[0])
        if cls not in vehicle_classes:
            continue

        x1, y1, x2, y2 = map(int, box_data.xyxy[0])
        detected_boxes.append(box(x1, y1, x2, y2))

        # cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

    occupied_count = 0

    for i, points in enumerate(parking_places):
        poly = parking_polygons[i]  # shapely Polygon
        polygon_np = np.array(points, dtype=np.int32)

        place_taken = False

        # Проверяем пересечение полигона с любой машиной
        for car_box in detected_boxes:
            if poly.intersects(car_box):
                place_taken = True
                break

        if place_taken:
            color = (0, 0, 255)  # красный
            occupied_count += 1
        else:
            color = (0, 255, 0)  # зелёный

        # ПОЛУПРОЗРАЧНАЯ ЗАЛИВКА (красная или зеленая)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [polygon_np], color)
        frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)

        # КОНТУР
        cv2.polylines(frame, [polygon_np], True, color, 2)

        # ID МЕСТА
        cv2.putText(frame, f"P{i + 1}", (points[0][0], points[0][1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Текст: занято / свободно
    free_count = len(parking_places) - occupied_count
    cv2.putText(frame, f"Occupied: {occupied_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(frame, f"Free: {free_count}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Parking Zones", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
