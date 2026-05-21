import os
import cv2
import shutil
import time
import zipfile
import urllib.request
from pathlib import Path
from typing import List

import numpy as np
from sklearn.cluster import DBSCAN

from insightface.app import FaceAnalysis

from src.face_alignment import detect_aligned
from src.face_detection import detect_faces
from src.facial_landmarks import detect_landmarks


PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

ZIP_PATH = os.path.join(MODELS_DIR, "buffalo_l.zip")
EXTRACT_DIR = os.path.join(MODELS_DIR, "buffalo_l")

BUFFALO_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
)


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

app = FaceAnalysis(name="buffalo_l", root=MODELS_DIR)
app.prepare(ctx_id=-1)


def box_iou(box_a, box_b):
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
    insight_faces = app.get(image_bgr)

    face_items = []

    for item, aligned_face in zip(landmark_list, aligned_faces):
        project_box = item["face_box"]

        best_embedding = None
        best_iou = 0

        for insight_face in insight_faces:
            insight_box = insight_face.bbox.astype(int)
            iou = box_iou(project_box, insight_box)

            if iou > best_iou:
                best_iou = iou
                best_embedding = insight_face.normed_embedding.astype(np.float32)

        # kep a low IoU threshold because the two detectors might create slightly different boxes
        if best_embedding is not None and best_iou > 0.15:
            face_items.append({
                "face": aligned_face,
                "embedding": best_embedding
            })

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
        identity_number = int(label) + 1

        if identity_number not in identity_counters:
            identity_counters[identity_number] = 0

        identity_counters[identity_number] += 1
        face_num = identity_counters[identity_number]

        filename = f"Identity_{identity_number}_face_{face_num}.jpg"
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