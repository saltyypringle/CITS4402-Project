# CITS4402-Project

## Project Structure
```text
CITS4402-Project/
├─ data/                        # input images for testing  
│  ├─ sample_images/                # 10 sample images provided
│  └─ test_images/                  # additional images found
├─ models/                  # pretrained model files (maybe)
├─ output/                  # saved processed images
├─ src/
│  ├─ face_detection.py             # face detection + skin segmentation
│  ├─ facial_landmarks.py           # facial landmark detection
│  ├─ face_alignment.py             # alignment, cropping, resizing
│  ├─ clustering.py                 # embeddings + identity clustering
│  └─ gui.py                        # tkinter GUI logic
├─ .gitignore               # ignored files
├─ main.py                  # launches the GUI and connects all the modules
├─ README.md                # project setup and notes
└─ requirements.txt         # python dependencies
```
## Setup
Create and activate a virtual environment:
```
python -m venv .venv
.\.venv\Scripts\activate
```
Install requirements:
```
pip install -r requirements.txt
```
Run from the project root folder:
```
python main.py
```