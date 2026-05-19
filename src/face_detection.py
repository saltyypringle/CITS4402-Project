import cv2
import numpy as np
import mediapipe as mp


def create_skin_mask(rgb_img):
    # create a binary skin mask with HSV colour thresholding
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)

    lower_skin = np.array([0, 20, 40], dtype=np.uint8)
    upper_skin = np.array([35, 255, 255], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask


def skin_ratio_in_box(skin_mask, box):
    x, y, w, h = box
    face_mask = skin_mask[y:y + h, x:x + w]

    if face_mask.size == 0:
        return 0

    return np.count_nonzero(face_mask) / face_mask.size


def detect_faces_haar(rgb_img):
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)

    # improve contrast a bit before Haar detection
    gray = cv2.equalizeHist(gray)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=4,
        minSize=(35, 35)
    )

    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]


def detect_faces_mediapipe(rgb_img):
    img_h, img_w = rgb_img.shape[:2]
    boxes = []

    mp_face_detection = mp.solutions.face_detection

    with mp_face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.65
    ) as face_detection:

        results = face_detection.process(rgb_img)

        if not results.detections:
            return boxes

        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box

            x = int(bbox.xmin * img_w)
            y = int(bbox.ymin * img_h)
            w = int(bbox.width * img_w)
            h = int(bbox.height * img_h)

            # clamp box to image boundaries
            x = max(0, x)
            y = max(0, y)
            w = min(w, img_w - x)
            h = min(h, img_h - y)

            if w > 25 and h > 25:
                boxes.append((x, y, w, h))

    return boxes


def box_iou(box_a, box_b):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)

    intersection = inter_w * inter_h
    union = aw * ah + bw * bh - intersection

    if union == 0:
        return 0

    return intersection / union


def merge_duplicate_boxes(boxes, iou_threshold=0.30):
    # sort larger boxes first
    boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)

    merged = []

    for box in boxes:
        duplicate = False

        for kept_box in merged:
            if box_iou(box, kept_box) > iou_threshold:
                duplicate = True
                break

        if not duplicate:
            merged.append(box)

    return merged


def filter_faces_with_skin(rgb_img, boxes):
    skin_mask = create_skin_mask(rgb_img)
    valid_faces = []

    for box in boxes:
        x, y, w, h = box

        # remove very weird shapes
        aspect_ratio = w / h
        if aspect_ratio < 0.55 or aspect_ratio > 1.60:
            continue

        skin_ratio = skin_ratio_in_box(skin_mask, box)

        # keep this low because lighting and makeup can make skin thresholding unreliable
        if skin_ratio > 0.03:
            valid_faces.append(box)

    return valid_faces


def detect_faces(rgb_img, use_skin_filter=True):
    # combine two detectors to reduce missed faces
    haar_faces = detect_faces_haar(rgb_img)
    mediapipe_faces = detect_faces_mediapipe(rgb_img)

    all_faces = haar_faces + mediapipe_faces
    merged_faces = merge_duplicate_boxes(all_faces)

    if use_skin_filter:
        merged_faces = filter_faces_with_skin(rgb_img, merged_faces)

    # expected 1 to 4 faces, so keep the largest 4 if extra boxes appear
    merged_faces = sorted(merged_faces, key=lambda b: b[2] * b[3], reverse=True)
    return merged_faces[:4]


def draw_face_boxes(rgb_img, faces):
    output = rgb_img.copy()

    for (x, y, w, h) in faces:
        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    return output


def process_face_detection(rgb_img):
    faces = detect_faces(rgb_img, use_skin_filter=True)
    output = draw_face_boxes(rgb_img, faces)

    return output, faces