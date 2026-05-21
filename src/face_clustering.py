# Identity clustering [20 + 10 marks]: Bulk process all images in the specified folder (Button B), extract
# the detected faces from each image and cluster them to find the number of unique identities. For
# example, your code processed 10 images and there were a total 24 faces detected but these 24 faces
# belong to only 6 distinct people. Your code must:
# a. Read images from one folder
# b. Save the bulk processed images (item c below) to a new folder called “Processed_Images” at
# the same location as the original folder containing the face images.
# c. Bulk processed output images should be the cropped aligned images of size 125 x 125
# (without landmarks). These images are to be saved with the filename format
# “Identity_N_face_M.jpg” (Or any image format such as .png)
# d. Display the clustering results as text on GUI e.g. “Total X images processed in S seconds. Y
# faces detected corresponding to Z unique identities.”
# e. If “Processed_Images” folder does not exist, your code should make a folder by this name. If
# it exists, your code should delete all files inside that folder before saving the new results to
# the folder so that results from two different runs of bulk processing do not mix.

import os
import zipfile
import urllib.request
from pathlib import Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

ZIP_PATH = os.path.join(MODELS_DIR, "buffalo_l.zip")
EXTRACT_DIR = os.path.join(MODELS_DIR, "buffalo_l")

BUFFALO_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
)


def download_file(url, dst_path):
    """
    Downloads the file from github to local path if it's missing.
    """
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)

    if os.path.exists(dst_path):
        return

    print(f"[INFO] Downloading buffalo_l.zip ...")

    urllib.request.urlretrieve(url, dst_path)

    print(f"[INFO] Download complete {dst_path}")


def ensure_buffalo_l_extracted():
    """
    Ensures buffalo_l model is available locally.
    Downloads + extracts only once.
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

    print(f"[INFO] Extraction complete {EXTRACT_DIR}")

    return EXTRACT_DIR


import cv2
import shutil
import time
from typing import List
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import pairwise_distances

from src.face_alignment import detect_aligned
from src.face_detection import detect_faces
from src.facial_landmarks import detect_landmarks

from insightface.model_zoo import get_model

model_dir = ensure_buffalo_l_extracted()

model_path = os.path.join(model_dir, "w600k_r50.onnx")

arcface_model = get_model(model_path, download=False)
arcface_model.prepare(ctx_id=-1)


def detect_and_align_faces(image_path: str) -> List[np.ndarray]:
    """
    Detects faces in an image, computes landmarks, and returns aligned face crops.

    Input: image path location
    Returns: List of face images as numpy arrays (each 125x125x3)
    """
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        return []

    rgb_img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    face_boxes = detect_faces(rgb_img, use_skin_filter=True)
    landmark_list = detect_landmarks(rgb_img, face_boxes)
    aligned_faces = detect_aligned(rgb_img, landmark_list)

    return aligned_faces


def extract_face_embedding(face_img):
    """
    Extract ArcFace embedding using InsightFace.

    Input: face_img: numpy array of aligned RGB face crop (125x125)
    Returns: numpy array of 512-d normalized embedding)
    """
    try:
        if face_img.ndim == 3 and face_img.shape[2] == 3:
            face_img = face_img.astype(np.float32)

        embedding = arcface_model.get_feat(face_img)
        embedding = np.array(embedding).flatten().astype(np.float32)

        # L2 normalize for cosine dbscan
        embedding = embedding / (np.linalg.norm(embedding) + 1e-8)

        return embedding

    except Exception as e:
        print(f"Embedding failed: {e}")
        return None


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
    Main function. It loads images then detects and aligns faces. Nect it extracts embeddings and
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
        if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    processed_faces = []
    embeddings = []
    face_metadata = []

    ### extract the faces
    for img_idx, img_path in enumerate(image_paths):
        aligned_faces = detect_and_align_faces(str(img_path))

        for face_idx, face in enumerate(aligned_faces):
            embedding = extract_face_embedding(face)

            # skip if the encoding failed
            if embedding is None:
                continue

            processed_faces.append(face)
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
