import cv2
import mediapipe as mp


# media face mesh landmark indices
RIGHT_EYE_POINTS = [33, 133]
LEFT_EYE_POINTS = [362, 263]
NOSE_TIP_POINT = 1


def average_points(points):
    # finds the centre point between multiple (x, y) points
    x = sum(p[0] for p in points) // len(points)
    y = sum(p[1] for p in points) // len(points)
    return (x, y)


def add_padding_to_face_box(face_box, img_shape, padding_ratio=0.25):
    # adds some padding around the face box
    # this is as MediaPipe may fail if the face is cropped too tightly
    x, y, w, h = face_box
    img_h, img_w = img_shape[:2]

    pad_x = int(w * padding_ratio)
    pad_y = int(h * padding_ratio)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(img_w, x + w + pad_x)
    y2 = min(img_h, y + h + pad_y)

    return x1, y1, x2, y2


def detect_landmarks_for_face(rgb_img, face_box):
    # detects right eye centre, left eye centre and nose tip
    x1, y1, x2, y2 = add_padding_to_face_box(face_box, rgb_img.shape)

    face_roi = rgb_img[y1:y2, x1:x2]

    if face_roi.size == 0:
        return None

    mp_face_mesh = mp.solutions.face_mesh

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5
    ) as face_mesh:

        results = face_mesh.process(face_roi)

        if not results.multi_face_landmarks:
            return None

        landmarks = results.multi_face_landmarks[0].landmark
        roi_h, roi_w = face_roi.shape[:2]

        def landmark_to_point(index):
            lx = int(landmarks[index].x * roi_w)
            ly = int(landmarks[index].y * roi_h)

            # convert from cropped face coordinates back to full image coordinates
            return (x1 + lx, y1 + ly)

        right_eye = average_points([
            landmark_to_point(RIGHT_EYE_POINTS[0]),
            landmark_to_point(RIGHT_EYE_POINTS[1])
        ])

        left_eye = average_points([
            landmark_to_point(LEFT_EYE_POINTS[0]),
            landmark_to_point(LEFT_EYE_POINTS[1])
        ])

        nose_tip = landmark_to_point(NOSE_TIP_POINT)

        return {
            "right_eye": right_eye,
            "left_eye": left_eye,
            "nose_tip": nose_tip
        }


def detect_landmarks(rgb_img, faces):
    # three mentioned landmarks for each face
    all_landmarks = []

    for face_box in faces:
        landmarks = detect_landmarks_for_face(rgb_img, face_box)

        if landmarks is not None and is_valid_landmark_geometry(face_box, landmarks):
            all_landmarks.append({
                "face_box": face_box,
                "landmarks": landmarks
            })

    return all_landmarks

def is_valid_landmark_geometry(face_box, landmarks):
    # checks whether the detected landmarks look like a real face
    x, y, w, h = face_box

    right_eye = landmarks["right_eye"]
    left_eye = landmarks["left_eye"]
    nose_tip = landmarks["nose_tip"]

    rx, ry = right_eye
    lx, ly = left_eye
    nx, ny = nose_tip

    # all landmarks should be roughly inside the detected face box
    for px, py in [right_eye, left_eye, nose_tip]:
        if not (x <= px <= x + w and y <= py <= y + h):
            return False

    # eyes should be roughly on the same horizontal level
    eye_y_diff = abs(ry - ly)
    if eye_y_diff > h * 0.25:
        return False

    # eyes should be far enough apart, but not super far
    eye_distance = abs(lx - rx)
    if eye_distance < w * 0.20 or eye_distance > w * 0.80:
        return False

    # nose should be below the average eye level
    avg_eye_y = (ry + ly) / 2
    if ny <= avg_eye_y:
        return False

    # nose should not be too low
    if ny > y + h * 0.90:
        return False

    return True


def draw_landmarks(rgb_img, landmarks_list):
    # right eye = red
    # left eye = green
    # nose tip = blue
    output = rgb_img.copy()

    for item in landmarks_list:
        landmarks = item["landmarks"]

        right_eye = landmarks["right_eye"]
        left_eye = landmarks["left_eye"]
        nose_tip = landmarks["nose_tip"]

        cv2.circle(output, right_eye, 6, (255, 0, 0), -1)
        cv2.circle(output, left_eye, 6, (0, 255, 0), -1)
        cv2.circle(output, nose_tip, 6, (0, 0, 255), -1)

    return output