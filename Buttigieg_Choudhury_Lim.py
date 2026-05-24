"""This file contains all the code written for the project. Running it will initialise and open the GUI"""

### IMPORT LIBRARIES ###
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import os
import time
import cv2
import shutil
import time
import zipfile
import urllib.request
import numpy as np
import mediapipe as mp
from pathlib import Path
from typing import List
from sklearn.cluster import DBSCAN
from insightface.app import FaceAnalysis
from cv2.typing import MatLike

### CONSTANTS ###
RIGHT_EYE_POINTS = [33, 133]
LEFT_EYE_POINTS = [362, 263]
NOSE_TIP_POINT = 1

CORNER_SIZE = 125
ALIGNED = {
    "landmarks": {"right_eye": (40, 40), "left_eye": (85, 40), "nose_tip": (63, 70)}
}

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

ZIP_PATH = os.path.join(MODELS_DIR, "buffalo_l.zip")
EXTRACT_DIR = os.path.join(MODELS_DIR, "buffalo_l")

BUFFALO_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
)


### ENSURE MODEL DOWNLOADED ###
def download_file(url, dst_path):
    """
    Downloads the model zip file if it is missing.
    """
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)

    if os.path.exists(dst_path):
        return

    print("[INFO] Downloading buffalo_l.zip ...")
    urllib.request.urlretrieve(url, dst_path)
    print(f"[INFO] Download complete: {dst_path}")


def ensure_buffalo_l_extracted():
    """
    Ensures the buffalo_l model folder is available locally.
    Downloads and extracts the model only once.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    # if the zip is it's missing then download it
    if not os.path.exists(ZIP_PATH):
        download_file(BUFFALO_URL, ZIP_PATH)

    # if it's already extracted then skip it
    if os.path.exists(EXTRACT_DIR) and len(os.listdir(EXTRACT_DIR)) > 0:
        return EXTRACT_DIR

    # otherwise extract
    print("[INFO] Extracting buffalo_l.zip ...")

    os.makedirs(EXTRACT_DIR, exist_ok=True)

    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(EXTRACT_DIR)

    print(f"[INFO] Extraction complete: {EXTRACT_DIR}")

    return EXTRACT_DIR


ensure_buffalo_l_extracted()

model_app = FaceAnalysis(name="buffalo_l", root=MODELS_DIR)
model_app.prepare(ctx_id=-1)


### FACIAL LANDMARKS ###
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
        min_detection_confidence=0.5,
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

        right_eye = average_points(
            [
                landmark_to_point(RIGHT_EYE_POINTS[0]),
                landmark_to_point(RIGHT_EYE_POINTS[1]),
            ]
        )

        left_eye = average_points(
            [
                landmark_to_point(LEFT_EYE_POINTS[0]),
                landmark_to_point(LEFT_EYE_POINTS[1]),
            ]
        )

        nose_tip = landmark_to_point(NOSE_TIP_POINT)

        return {"right_eye": right_eye, "left_eye": left_eye, "nose_tip": nose_tip}


def detect_landmarks(rgb_img, faces):
    # three mentioned landmarks for each face
    all_landmarks = []

    for face_box in faces:
        landmarks = detect_landmarks_for_face(rgb_img, face_box)

        if landmarks is not None and is_valid_landmark_geometry(face_box, landmarks):
            all_landmarks.append({"face_box": face_box, "landmarks": landmarks})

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


### FACE DETECTION ###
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
    face_mask = skin_mask[y : y + h, x : x + w]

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
        gray, scaleFactor=1.05, minNeighbors=4, minSize=(35, 35)
    )

    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]


def detect_faces_mediapipe(rgb_img):
    img_h, img_w = rgb_img.shape[:2]
    boxes = []

    mp_face_detection = mp.solutions.face_detection

    with mp_face_detection.FaceDetection(
        model_selection=1, min_detection_confidence=0.65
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


def box_iou_1(box_a, box_b):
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
            if box_iou_1(box, kept_box) > iou_threshold:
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

    for x, y, w, h in faces:
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)

    return output


def process_face_detection(rgb_img):
    faces = detect_faces(rgb_img, use_skin_filter=True)
    output = draw_face_boxes(rgb_img, faces)

    return output, faces


### FACE ALIGNMENT ###
def horizontal_angle(p1, p2):
    return np.rad2deg(np.arctan2(*(np.array(p1) - np.array(p2))[::-1]))


def rotate(p, origin=(0, 0), degrees=0):
    angle = np.deg2rad(degrees)
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    o = np.atleast_2d(origin)
    p = np.atleast_2d(p)
    return np.squeeze((R @ (p.T - o.T) + o.T).T)


def detect_aligned(rgb_img: MatLike, landmarks_list):
    all_aligned: list[MatLike] = []

    for i, lm_dict in enumerate(item["landmarks"] for item in landmarks_list):
        output = rgb_img.copy()

        angle = horizontal_angle(lm_dict["left_eye"], lm_dict["right_eye"])
        print(lm_dict)
        print(angle)

        M = cv2.getRotationMatrix2D(lm_dict["nose_tip"], angle, 1)
        output = cv2.warpAffine(output, M, output.shape[1::-1])

        left_eye, right_eye = rotate(
            (lm_dict["right_eye"], lm_dict["left_eye"]), lm_dict["nose_tip"], -angle
        )
        M = cv2.getAffineTransform(
            np.array(
                [
                    left_eye,
                    right_eye,
                    (np.mean([left_eye, right_eye], axis=0)[0], lm_dict["nose_tip"][1]),
                ],
                np.float32,
            ),
            np.array([(40, 40), (85, 40), (62.5, 70)], np.float32),
        )
        output = cv2.warpAffine(output, M, output.shape[1::-1])

        all_aligned.append(output[:125, :125])

    return all_aligned


def draw_aligned(rgb_img: MatLike, aligned_list: list[MatLike]):
    output = rgb_img.copy()

    for i, a in enumerate(aligned_list):
        corner_x = i % 2 * (output.shape[1] - CORNER_SIZE)
        corner_y = i // 2 * (output.shape[0] - CORNER_SIZE)

        output[corner_y : corner_y + 125, corner_x : corner_x + 125] = a

        cv2.rectangle(
            output,
            (corner_x, corner_y),
            (corner_x + 125, corner_y + 125),
            (255, 255, 255),
            2,
        )

        output = draw_landmarks(
            output,
            [
                {
                    "landmarks": {
                        key: (corner_x + x, corner_y + y)
                        for key, (x, y) in ALIGNED["landmarks"].items()
                    }
                }
            ],
        )

    return output


### FACE CLUSTERING ###
def box_iou_2(box_a, box_b):
    """
    Calculates overlap between two face boxes.

    Input:
        box_a: Project face box in (x, y, w, h) format
        box_b: InsightFace face box in (x1, y1, x2, y2) format
    Returns:
        IoU score between 0 and 1
    """
    ax, ay, aw, ah = box_a
    ax2 = ax + aw
    ay2 = ay + ah

    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax, bx1)
    inter_y1 = max(ay, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)

    intersection = inter_w * inter_h
    union = (aw * ah) + ((bx2 - bx1) * (by2 - by1)) - intersection

    if union == 0:
        return 0

    return intersection / union


def detect_and_align_faces(image_path: str) -> List[dict]:
    """
    Detects faces in an image, computes landmarks, and returns aligned face crops
    with their corresponding InsightFace embeddings.

    Input: image path location
    Returns: List of dictionaries containing:
        - face: aligned face image as numpy array, 125x125x3
        - embedding: normalized identity embedding
    """
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        return []

    rgb_img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # face detection, landmark detection, and alignment
    face_boxes = detect_faces(rgb_img, use_skin_filter=True)
    landmark_list = detect_landmarks(rgb_img, face_boxes)
    aligned_faces = detect_aligned(rgb_img, landmark_list)

    # insightface for stronger identity embeddings from the original image
    insight_faces = model_app.get(image_bgr)

    face_items = []

    for item, aligned_face in zip(landmark_list, aligned_faces):
        project_box = item["face_box"]

        best_embedding = None
        best_iou = 0

        for insight_face in insight_faces:
            insight_box = insight_face.bbox.astype(int)
            iou = box_iou_2(project_box, insight_box)

            if iou > best_iou:
                best_iou = iou
                best_embedding = insight_face.normed_embedding.astype(np.float32)

        # kep a low IoU threshold because the two detectors might create slightly different boxes
        if best_embedding is not None and best_iou > 0.15:
            face_items.append({"face": aligned_face, "embedding": best_embedding})

    return face_items


def extract_face_embedding(face_item):
    """
    Extracts the embedding stored for a detected face.

    Input:
        face_item: dictionary returned by detect_and_align_faces()
    Returns:
        normalized embedding vector
    """
    embedding = face_item["embedding"]

    # normalise again for cosine dbscan
    embedding = embedding / (np.linalg.norm(embedding) + 1e-8)

    return embedding


def save_face_image(face: np.ndarray, path: Path):
    """
    Saves a face image to disk using OpenCV.

    Input:
        face: Face image
        path: Location to save image
    """
    face_uint8 = face.astype(np.uint8)

    if face_uint8.ndim == 3 and face_uint8.shape[2] == 3:
        face_uint8 = cv2.cvtColor(face_uint8, cv2.COLOR_RGB2BGR)

    cv2.imwrite(str(path), face_uint8)


def prepare_output_folder(base_folder: Path) -> Path:
    """
    Deals with the 'Processed_Images' folder.
    Either creates it or cleans it.
    """
    output_folder = base_folder / "Processed_Images"

    if output_folder.exists():
        # get rid of all of the files inside
        for file in output_folder.iterdir():
            if file.is_file():
                file.unlink()
            elif file.is_dir():
                shutil.rmtree(file)
    else:
        output_folder.mkdir()

    return output_folder


def process_images_in_folder(folder_path: str):
    """
    Main function. It loads images then detects and aligns faces. Next it extracts embeddings and
    clusters identities.

    Input: folder_path: Location of folder containing images
    Returns: Summary stats
    """
    start_time = time.time()

    folder = Path(folder_path)
    output_folder = prepare_output_folder(folder)

    image_paths = [
        path
        for path in folder.iterdir()
        if path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
    ]

    processed_faces = []
    embeddings = []
    face_metadata = []

    ### extract the faces
    for img_idx, img_path in enumerate(image_paths):
        face_items = detect_and_align_faces(str(img_path))

        for face_idx, face_item in enumerate(face_items):
            embedding = extract_face_embedding(face_item)

            # skip if the encoding failed
            if embedding is None:
                continue

            processed_faces.append(face_item["face"])
            embeddings.append(embedding)
            face_metadata.append((img_idx, face_idx))

    faces = processed_faces

    # end early if no embeddings
    if len(embeddings) == 0:
        return {
            "images": len(image_paths),
            "faces": 0,
            "identities": 0,
            "time": time.time() - start_time,
        }

    embeddings = np.array(embeddings, dtype=np.float32)

    # L2 normalize embeddings for better distance metric reliability
    embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)

    ### clustering using DBSCAN
    labels = DBSCAN(eps=0.7, min_samples=1, metric="cosine").fit_predict(embeddings)
    unique_identities = len(set(labels))

    ### results
    identity_counters = {}

    for i, (face, label) in enumerate(zip(faces, labels)):
        if label not in identity_counters:
            identity_counters[label] = 0

        identity_counters[label] += 1
        face_num = identity_counters[label]

        filename = f"Identity_{label}_face_{face_num}.jpg"
        save_path = output_folder / filename

        # save image
        save_face_image(face, save_path)

    ### final stats
    total_time = time.time() - start_time

    return {
        "images": len(image_paths),
        "faces": len(faces),
        "identities": unique_identities,
        "time": total_time,
    }


### GUI ###
CANVAS_WIDTH = 500
CANVAS_HEIGHT = 380

# keep image references so tkinter does not garbage collect them
input_tk = None
output_tk = None


class FaceProjectGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("CITS4402 Face Detection and Matching")
        self.root.geometry("1200x760")
        self.root.minsize(1100, 700)
        self.root.resizable(True, True)

        self.build_gui()

    def build_gui(self):
        # title
        title_label = tk.Label(
            self.root,
            text="CITS4402 Project 2026 - Face Detection and Matching",
            font=("Arial", 16, "bold"),
        )
        title_label.pack(pady=10)

        # img frame
        image_frame = tk.Frame(self.root)
        image_frame.pack(pady=10)

        self.input_canvas = self.create_preview_panel(image_frame, "Input Image", 0)
        self.output_canvas = self.create_preview_panel(
            image_frame, "Processed Output", 1
        )

        # button frame
        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=15)

        single_button = tk.Button(
            button_frame,
            text="Button A: Single Image",
            width=22,
            command=self.load_single_image,
        )
        single_button.grid(row=0, column=0, padx=15)

        bulk_button = tk.Button(
            button_frame,
            text="Button B: Bulk Processing",
            width=22,
            command=self.bulk_process_folder,
        )
        bulk_button.grid(row=0, column=1, padx=15)

        clear_button = tk.Button(
            button_frame, text="Clear Display", width=18, command=self.clear_display
        )
        clear_button.grid(row=0, column=2, padx=15)

        # message
        message_frame = tk.Frame(self.root)
        message_frame.pack(fill="both", expand=True, padx=30, pady=20)

        result_heading = tk.Label(
            message_frame, text="Processing Log", font=("Arial", 12, "bold")
        )
        result_heading.pack(anchor="w", pady=(0, 8))

        self.result_text = tk.Text(
            message_frame,
            height=10,
            wrap="word",
            font=("Consolas", 10),
            padx=10,
            pady=8,
            bg="#f5f6f8",
            fg="#1f2937",
            insertbackground="#1f2937",
            relief="flat",
            bd=0,
            state="disabled",
        )
        self.result_text.pack(fill="both", expand=True)

        self.result_text.tag_configure("info", foreground="#1f2937")
        self.result_text.tag_configure("success", foreground="#065f46")
        self.result_text.tag_configure("divider", foreground="#6b7280")

        self.write_message("GUI ready. Select a single image or a folder to begin.")

    def create_preview_panel(self, parent, title, col):
        frame = tk.Frame(parent)
        frame.grid(row=0, column=col, padx=20)

        heading = tk.Label(frame, text=title, font=("Arial", 12, "bold"))
        heading.pack(pady=(0, 8))

        canvas = tk.Canvas(
            frame,
            width=CANVAS_WIDTH,
            height=CANVAS_HEIGHT,
            bg="lightgray",
            bd=2,
            relief="sunken",
        )
        canvas.pack()

        return canvas

    def prepare_image_for_canvas(
        self, img, max_width=CANVAS_WIDTH, max_height=CANVAS_HEIGHT
    ):
        """Resize image to fit canvas while preserving aspect ratio"""
        h, w = img.shape[:2]
        scale = min(max_width / w, max_height / h)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))

        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        pil_img = Image.fromarray(resized)
        return ImageTk.PhotoImage(pil_img)

    def show_on_canvas(self, canvas, img, image_type):
        """Display RGB image centred on canvas"""
        global input_tk, output_tk

        img_tk = self.prepare_image_for_canvas(img)

        canvas.delete("all")
        x = CANVAS_WIDTH // 2
        y = CANVAS_HEIGHT // 2
        canvas.create_image(x, y, image=img_tk, anchor="center")

        if image_type == "input":
            input_tk = img_tk
        elif image_type == "output":
            output_tk = img_tk

    def write_message(self, message, level="info"):
        timestamp = time.strftime("%H:%M:%S")
        prefix = {"info": "INFO", "success": "DONE", "divider": "----"}.get(
            level, "INFO"
        )

        self.result_text.config(state="normal")
        if level == "divider":
            self.result_text.insert("end", f"{'-' * 62}\n", "divider")
        else:
            self.result_text.insert(
                "end", f"[{timestamp}] {prefix}: {message}\n", level
            )
        self.result_text.config(state="disabled")
        self.result_text.see("end")

    def clear_display(self):
        self.input_canvas.delete("all")
        self.output_canvas.delete("all")
        self.result_text.config(state="normal")
        self.result_text.delete("1.0", "end")
        self.result_text.config(state="disabled")
        self.write_message("Display cleared.")

    def load_single_image(self):
        file_path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")],
        )

        if not file_path:
            return

        bgr = cv2.imread(file_path)
        if bgr is None:
            messagebox.showerror("Error", "Failed to load image.")
            return

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.show_on_canvas(self.input_canvas, rgb, "input")

        self.write_message(f"Loaded single image: {file_path}")

        # placeholder processing
        start_time = time.time()
        processed_rgb, summary_message = self.process_single_image(rgb)
        elapsed = time.time() - start_time

        self.show_on_canvas(self.output_canvas, processed_rgb, "output")
        self.write_message(summary_message, "success")
        self.write_message(f"Processing time: {elapsed:.2f} seconds")
        self.write_message("", "divider")

    def bulk_process_folder(self):
        folder_path = filedialog.askdirectory(title="Select a folder of images")

        if not folder_path:
            return

        self.write_message(f"Selected folder: {folder_path}")

        start_time = time.time()

        try:
            results = process_images_in_folder(folder_path)
            summary_message = (
                f"Total {results['images']} images processed in {results['time']:.2f} seconds. "
                f"{results['faces']} faces detected corresponding to {results['identities']} unique identities."
            )
            self.write_message(summary_message, "success")
        except Exception as exc:
            error_message = f"Bulk processing failed: {exc}"
            self.write_message(error_message, "info")
            messagebox.showerror("Error", error_message)
            return

        elapsed = time.time() - start_time
        self.write_message(f"Bulk processing time: {elapsed:.2f} seconds")
        self.write_message("", "divider")

    def process_single_image(self, rgb_img):
        # question 2 - face detection
        detected_img, faces = process_face_detection(rgb_img)

        # question 3 - landmark detection
        landmarks_list = detect_landmarks(rgb_img, faces)

        # question 4 - alignment and display
        aligned_list = detect_aligned(rgb_img, landmarks_list)

        # only keep boxes where landmarks were valid
        confirmed_faces = [item["face_box"] for item in landmarks_list]

        processed_img = rgb_img.copy()

        for x, y, w, h in confirmed_faces:
            cv2.rectangle(processed_img, (x, y), (x + w, y + h), (0, 255, 0), 2)

        processed_img = draw_landmarks(processed_img, landmarks_list)

        processed_img = draw_aligned(processed_img, aligned_list)

        summary = (
            f"Single image found {len(confirmed_faces)} confirmed face(s). "
            f"Initial detections: {len(faces)}. "
            f"Landmarks detected for {len(landmarks_list)} face(s)."
        )

        return processed_img, summary

    # PLACEHOLDERS
    def process_bulk_folder_placeholder(self, folder_path):
        """
        temporary placeholder
        """
        processed_folder = os.path.join(folder_path, "Processed_Images")
        os.makedirs(processed_folder, exist_ok=True)

        image_files = [
            f
            for f in os.listdir(folder_path)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
        ]

        summary = (
            f"Bulk placeholder processing complete. Found {len(image_files)} image(s). "
            f"Output folder: {processed_folder}"
        )
        return summary


### MAIN LOOP ###
def main():
    root = tk.Tk()
    app = FaceProjectGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
