# Real-Time Face Detection App
**Python · OpenCV · Haar Cascade · DNN ResNet SSD**

Detects faces, eyes, and smiles in real time from your webcam or any video file. Supports two detection engines: the fast classic Haar Cascade and the more accurate deep learning DNN model.

---

## Features
- Real-time webcam face detection with live FPS counter
- Eye detection inside each detected face
- Optional smile detection
- Privacy blur mode (blurs detected faces)
- Screenshot capture with one keypress
- Still image mode (`detect_image.py`)
- CLI flags for full control
- Two engines: Haar Cascade (fast) or DNN ResNet SSD (accurate)

---

## Quick start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run with webcam (default)
```bash
python face_detection.py
```

### 3. Run on a video file
```bash
python face_detection.py --source my_video.mp4
```

### 4. Detect faces in a still image
```bash
python detect_image.py --image photo.jpg
```

---

## Keyboard controls (during live detection)

| Key | Action |
|-----|--------|
| `Q` or `ESC` | Quit |
| `S` | Save screenshot |
| `B` | Toggle face blur (privacy mode) |
| `E` | Toggle eye detection |

---

## CLI options

```bash
python face_detection.py [options]

Options:
  --source PATH       Video file path or camera index (default: webcam 0)
  --camera INT        Camera index if multiple cameras (default: 0)
  --dnn               Use DNN deep learning model instead of Haar cascade
  --blur              Start with blur mode ON (privacy)
  --no-eyes           Disable eye detection
  --smile             Enable smile detection
  --confidence FLOAT  DNN confidence threshold 0.0–1.0 (default: 0.5)
```

---

## Detection modes

### Haar Cascade (default)
- Built into OpenCV — no extra files needed
- Very fast, works on CPU
- Best for frontal faces in good lighting
- May miss tilted or partially visible faces

### DNN ResNet SSD (--dnn flag)
- More accurate, handles angled/side faces
- Requires downloading 2 model files (see below)
- Still runs at real-time speeds on CPU

#### Downloading DNN model files
Create a `models/` folder and download:
```
https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel
→ Save as: models/res10_300x300_ssd.caffemodel

https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt
→ Save as: models/deploy.prototxt
```

Then run:
```bash
python face_detection.py --dnn
```

---

## Project structure
```
face_detection/
├── face_detection.py    # Main app (webcam / video)
├── detect_image.py      # Still image detection
├── requirements.txt
├── README.md
└── models/              # (optional) DNN model files
    ├── deploy.prototxt
    └── res10_300x300_ssd.caffemodel
```

---

## Troubleshooting

**Camera not opening:**
Try `--camera 1` if you have multiple cameras, or check permissions on macOS (System Settings → Privacy → Camera).

**Low FPS:**
Switch to `tiny` Haar cascade: edit `CONFIG["scale_factor"]` to `1.3` and `CONFIG["min_neighbors"]` to `3`.

**Too many false positives:**
Increase `min_neighbors` to `7` or `8` in the CONFIG dict.

**Smile detection is slow:**
It's disabled by default. Only enable with `--smile` if needed.
