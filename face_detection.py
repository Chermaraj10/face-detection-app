"""
Real-Time Face Detection App
Uses OpenCV with Haar Cascades + optional DNN deep learning model.
Detects faces, eyes, and smiles from webcam or video file.
"""

import cv2
import sys
import time
import argparse
import numpy as np
from pathlib import Path


# ── Configuration ──────────────────────────────────────────────
CONFIG = {
    "camera_index": 0,          # 0 = default webcam, 1 = external camera
    "frame_width": 1280,
    "frame_height": 720,
    "display_fps": True,
    "detect_eyes": True,        # Eye detection inside each face
    "detect_smile": False,      # Smile detection (can be slow)
    "use_dnn": False,           # True = deep learning model, False = Haar cascade
    "dnn_confidence": 0.5,      # Minimum confidence for DNN detections
    "scale_factor": 1.1,        # Haar cascade: how much image shrinks per scale
    "min_neighbors": 5,         # Haar cascade: quality vs speed tradeoff
    "min_face_size": (60, 60),  # Minimum face size to detect (pixels)
    "blur_faces": False,        # Blur detected faces (privacy mode)
}

# Colors (BGR format for OpenCV)
COLOR_FACE    = (0, 255, 100)    # Green
COLOR_EYE     = (255, 200, 0)    # Blue-ish
COLOR_SMILE   = (0, 200, 255)    # Yellow
COLOR_TEXT    = (255, 255, 255)  # White
COLOR_BOX_BG  = (0, 0, 0)       # Black
COLOR_DNN     = (0, 120, 255)    # Orange for DNN mode


# ── Haar Cascade Detector ──────────────────────────────────────
class HaarDetector:
    """
    Face detector using OpenCV's classic Haar Cascade classifiers.
    Fast and works without GPU. Best for frontal faces.
    """
    def __init__(self, config: dict):
        self.config = config

        # Load pre-trained cascade files bundled with OpenCV
        self.face_cascade  = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.eye_cascade   = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )
        self.smile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_smile.xml"
        )

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Detect faces (and optionally eyes/smiles) in a frame.
        Returns a list of detection dicts with bounding boxes.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)  # Improve contrast

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=self.config["scale_factor"],
            minNeighbors=self.config["min_neighbors"],
            minSize=self.config["min_face_size"],
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        results = []
        for (x, y, w, h) in (faces if len(faces) > 0 else []):
            face_data = {"box": (x, y, w, h), "eyes": [], "smiles": []}

            face_gray  = gray[y:y+h, x:x+w]
            face_color = frame[y:y+h, x:x+w]

            # Detect eyes inside each face region
            if self.config["detect_eyes"]:
                eyes = self.eye_cascade.detectMultiScale(
                    face_gray,
                    scaleFactor=1.1,
                    minNeighbors=10,
                    minSize=(20, 20),
                )
                face_data["eyes"] = [(ex, ey, ew, eh) for (ex, ey, ew, eh) in eyes]

            # Detect smile inside each face region
            if self.config["detect_smile"]:
                smiles = self.smile_cascade.detectMultiScale(
                    face_gray,
                    scaleFactor=1.7,
                    minNeighbors=20,
                    minSize=(25, 25),
                )
                face_data["smiles"] = [(sx, sy, sw, sh) for (sx, sy, sw, sh) in smiles]

            results.append(face_data)

        return results


# ── DNN Deep Learning Detector ─────────────────────────────────
class DNNDetector:
    """
    Face detector using OpenCV's DNN module with a pre-trained
    ResNet SSD model. More accurate, handles tilted/side faces.
    Requires downloading model files (see README).
    """
    MODEL_URL  = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
    CONFIG_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"

    def __init__(self, config: dict):
        self.config = config
        model_path  = Path("models/res10_300x300_ssd.caffemodel")
        config_path = Path("models/deploy.prototxt")

        if not model_path.exists() or not config_path.exists():
            print("⚠️  DNN model files not found. Falling back to Haar cascade.")
            print(f"   Download:\n   {self.MODEL_URL}\n   {self.CONFIG_URL}")
            print("   Place both files in a 'models/' folder next to this script.")
            raise FileNotFoundError("DNN model files missing")

        self.net = cv2.dnn.readNetFromCaffe(str(config_path), str(model_path))

    def detect(self, frame: np.ndarray) -> list[dict]:
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            1.0, (300, 300), (104.0, 177.0, 123.0)
        )
        self.net.setInput(blob)
        detections = self.net.forward()

        results = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence < self.config["dnn_confidence"]:
                continue

            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            bw, bh = x2 - x1, y2 - y1
            results.append({
                "box": (x1, y1, bw, bh),
                "confidence": float(confidence),
                "eyes": [],
                "smiles": [],
            })

        return results


# ── Rendering / Drawing ────────────────────────────────────────
def draw_detections(frame: np.ndarray, detections: list[dict], use_dnn: bool, blur: bool) -> np.ndarray:
    """Draw bounding boxes and labels on the frame."""
    face_color = COLOR_DNN if use_dnn else COLOR_FACE

    for i, det in enumerate(detections):
        x, y, w, h = det["box"]

        # Optional: blur the face region for privacy
        if blur:
            face_roi = frame[y:y+h, x:x+w]
            frame[y:y+h, x:x+w] = cv2.GaussianBlur(face_roi, (51, 51), 30)

        # Draw face bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), face_color, 2)

        # Rounded corner effect (small inner rects at corners)
        corner_len = 16
        thickness  = 3
        for cx, cy, dx, dy in [
            (x, y, 1, 1), (x + w, y, -1, 1),
            (x, y + h, 1, -1), (x + w, y + h, -1, -1)
        ]:
            cv2.line(frame, (cx, cy), (cx + dx * corner_len, cy), face_color, thickness)
            cv2.line(frame, (cx, cy), (cx, cy + dy * corner_len), face_color, thickness)

        # Label
        conf_text = f"{det['confidence']:.0%}" if "confidence" in det else ""
        label     = f"Face {i + 1}  {conf_text}".strip()
        label_y   = y - 8 if y > 20 else y + h + 20

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x, label_y - th - 4), (x + tw + 8, label_y + 4), face_color, -1)
        cv2.putText(frame, label, (x + 4, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # Draw eyes
        for (ex, ey, ew, eh) in det.get("eyes", []):
            eye_cx = x + ex + ew // 2
            eye_cy = y + ey + eh // 2
            cv2.circle(frame, (eye_cx, eye_cy), ew // 2, COLOR_EYE, 2)

        # Draw smiles
        for (sx, sy, sw, sh) in det.get("smiles", []):
            cv2.rectangle(frame, (x + sx, y + sy), (x + sx + sw, y + sy + sh), COLOR_SMILE, 2)

    return frame


def draw_hud(frame: np.ndarray, fps: float, face_count: int, mode: str) -> np.ndarray:
    """Draw HUD overlay: FPS, face count, detection mode."""
    h, w = frame.shape[:2]

    # Semi-transparent top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 44), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_TEXT, 1, cv2.LINE_AA)

    # Face count
    face_label = f"Faces: {face_count}"
    cv2.putText(frame, face_label, (160, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_FACE, 1, cv2.LINE_AA)

    # Mode
    cv2.putText(frame, f"Mode: {mode}", (300, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 1, cv2.LINE_AA)

    # Controls hint (bottom)
    hint = "Q = quit  |  S = screenshot  |  B = blur toggle  |  E = eyes toggle"
    cv2.putText(frame, hint, (12, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 140, 140), 1, cv2.LINE_AA)

    return frame


# ── Screenshot ─────────────────────────────────────────────────
def save_screenshot(frame: np.ndarray) -> str:
    filename = f"screenshot_{int(time.time())}.jpg"
    cv2.imwrite(filename, frame)
    return filename


# ── Main App ───────────────────────────────────────────────────
def run(source=None, config=None):
    if config is None:
        config = CONFIG

    # Initialize detector
    detector = None
    mode_name = "Haar Cascade"
    if config["use_dnn"]:
        try:
            detector  = DNNDetector(config)
            mode_name = "DNN ResNet SSD"
        except FileNotFoundError:
            pass
    if detector is None:
        detector  = HaarDetector(config)
        mode_name = "Haar Cascade"

    # Open video source (webcam or file)
    cap_source = source if source else config["camera_index"]
    cap = cv2.VideoCapture(cap_source)

    if not cap.isOpened():
        print(f"❌ Cannot open video source: {cap_source}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config["frame_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config["frame_height"])

    print(f"\n✅ Face Detection App started")
    print(f"   Mode   : {mode_name}")
    print(f"   Source : {'Webcam' if source is None else source}")
    print(f"   Press Q to quit, S for screenshot\n")

    # FPS tracking
    fps         = 0.0
    frame_times = []
    blur_faces  = config["blur_faces"]
    detect_eyes = config["detect_eyes"]

    while True:
        t_start = time.time()

        ret, frame = cap.read()
        if not ret:
            print("⚠️  No frame received. Exiting.")
            break

        # Flip horizontally for natural mirror view (webcam only)
        if source is None:
            frame = cv2.flip(frame, 1)

        # Run detection
        detections = detector.detect(frame)

        # Draw detections
        frame = draw_detections(frame, detections, config["use_dnn"], blur_faces)

        # Draw HUD
        frame = draw_hud(frame, fps, len(detections), mode_name)

        cv2.imshow("Real-Time Face Detection  |  Press Q to quit", frame)

        # FPS calculation (rolling average)
        elapsed = time.time() - t_start
        frame_times.append(elapsed)
        if len(frame_times) > 30:
            frame_times.pop(0)
        fps = 1.0 / (sum(frame_times) / len(frame_times))

        # Keyboard controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:           # Q or ESC → quit
            break
        elif key == ord("s"):                       # S → screenshot
            fname = save_screenshot(frame)
            print(f"📸 Screenshot saved: {fname}")
        elif key == ord("b"):                       # B → toggle blur
            blur_faces = not blur_faces
            print(f"🔒 Blur faces: {'ON' if blur_faces else 'OFF'}")
        elif key == ord("e"):                       # E → toggle eye detection
            detect_eyes = not detect_eyes
            config["detect_eyes"] = detect_eyes
            print(f"👁️  Eye detection: {'ON' if detect_eyes else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()
    print("\n👋 Closed. Goodbye!")


# ── CLI Entry Point ────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-Time Face Detection App")
    parser.add_argument("--source",     default=None,  help="Video file path or camera index (default: 0)")
    parser.add_argument("--dnn",        action="store_true", help="Use DNN model instead of Haar cascade")
    parser.add_argument("--blur",       action="store_true", help="Blur detected faces (privacy mode)")
    parser.add_argument("--no-eyes",    action="store_true", help="Disable eye detection")
    parser.add_argument("--smile",      action="store_true", help="Enable smile detection")
    parser.add_argument("--confidence", type=float, default=0.5, help="DNN confidence threshold (0-1)")
    parser.add_argument("--camera",     type=int,   default=0,   help="Camera index (default: 0)")
    args = parser.parse_args()

    CONFIG["use_dnn"]        = args.dnn
    CONFIG["blur_faces"]     = args.blur
    CONFIG["detect_eyes"]    = not args.no_eyes
    CONFIG["detect_smile"]   = args.smile
    CONFIG["dnn_confidence"] = args.confidence
    CONFIG["camera_index"]   = args.camera

    source = args.source if args.source else None
    if source and source.isdigit():
        source = int(source)

    run(source=source, config=CONFIG)
