import os
import time
import cv2
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

from src.face_alignment import detect_aligned, draw_aligned
from src.face_clustering import process_images_in_folder
from src.face_detection import process_face_detection
from src.facial_landmarks import detect_landmarks, draw_landmarks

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
