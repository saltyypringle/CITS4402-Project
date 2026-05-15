import cv2
import numpy as np


def create_skin_mask(rgb_img):
    # create a binary skin mask with HSV colour thresholding
    # this will help detect skin coloured pixels in the box
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)

    # general HSV range for skin tones
    # mightt need tweaking for lighting
    lower_skin = np.array([0, 20, 40], dtype=np.uint8)
    upper_skin = np.array([35, 255, 255], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    # removes the small noise and fills gaps
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask


def detect_faces(rgb_img, use_skin_filter=True):
    # detects faces using OpenCV's Haar cascade detector
    # returns a list of face boxes as (x,y,w,h)

    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    detected_faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    if not use_skin_filter:
        return list(detected_faces)

    skin_mask = create_skin_mask(rgb_img)
    valid_faces = []

    for (x, y, w, h) in detected_faces:
        face_mask = skin_mask[y:y + h, x:x + w]

        if face_mask.size == 0:
            continue

        skin_ratio = np.count_nonzero(face_mask) / face_mask.size

        # post-processing filter
        # if this is too strict, reduce to 0.05
        # if it allows false positives, increase to 0.15 or 0.20
        if skin_ratio > 0.10:
            valid_faces.append((x, y, w, h))

    return valid_faces


def draw_face_boxes(rgb_img, faces):
    # draws a green box around a detected face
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
    # detects faces, applies skin colour filtering, and draws boxes
    faces = detect_faces(rgb_img, use_skin_filter=True)
    output = draw_face_boxes(rgb_img, faces)

    return output, faces