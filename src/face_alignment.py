import cv2
from cv2.typing import MatLike
import numpy as np

from src.facial_landmarks import draw_landmarks


CORNER_SIZE = 125
ALIGNED = {"landmarks": {
    "right_eye": (40, 40),
    "left_eye": (85, 40),
    "nose_tip": (63, 70)
}}


def detect_aligned(rgb_img: MatLike, landmarks_list):
    all_aligned: list[MatLike] = []

    for i, lm_dict in enumerate(item["landmarks"] for item in landmarks_list):
        output = rgb_img.copy()

        M = cv2.getAffineTransform(
            np.array([
                lm_dict["right_eye"],
                lm_dict["left_eye"],
                lm_dict["nose_tip"]
            ], np.float32),
            np.array([
                (40, 40),
                (85, 40),
                (63, 70)
            ], np.float32)
        )
        output = cv2.warpAffine(
            output,
            M,
            output.shape[1::-1]
        )

        all_aligned.append(output[:125, :125])

    return all_aligned


def draw_aligned(rgb_img: MatLike, aligned_list: list[MatLike]):
    output = rgb_img.copy()

    for i, a in enumerate(aligned_list):
        corner_x = i % 2 * (output.shape[1] - CORNER_SIZE)
        corner_y = i // 2 * (output.shape[0] - CORNER_SIZE)

        output[corner_y:corner_y + 125, corner_x:corner_x + 125] = a

        cv2.rectangle(
            output,
            (corner_x, corner_y),
            (corner_x + 125, corner_y + 125),
            (255, 255, 255),
            2
        )

        output = draw_landmarks(
            output,
            [{"landmarks": {key: (corner_x + x, corner_y + y) for key, (x, y) in ALIGNED["landmarks"].items()}}]
        )

    return output
