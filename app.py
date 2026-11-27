import os
import sys
import time
import cv2
import mediapipe as mp
import numpy as np
import gradio as gr
from ultralytics import YOLO

# Add the driver_state_detection subfolder to Python path so imports work
sys.path.append(os.path.join(os.path.dirname(__file__), "driver_state_detection"))

from attention_scorer import AttentionScorer as AttScorer
from eye_detector import EyeDetector as EyeDet
from pose_estimation import HeadPoseEstimator as HeadPoseEst
from utils import get_landmarks

# Initialize MediaPipe FaceMesh
Detector = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    refine_landmarks=True,
)

# Initialize Eye Detector, Head Pose Estimator, and Attention Scorer
Eye_det = EyeDet(show_processing=False)
Head_pose = HeadPoseEst(show_axis=True, camera_matrix=None, dist_coeffs=None)

Scorer = AttScorer(
    t_now=time.perf_counter(),
    ear_thresh=0.15,
    gaze_time_thresh=2.0,
    roll_thresh=30,
    pitch_thresh=20,
    yaw_thresh=30,
    ear_time_thresh=2.0,
    gaze_thresh=0.2,
    pose_time_thresh=2.5,
    verbose=False,
)

# Load YOLO model using relative path so it works both locally and in the cloud
model_path = os.path.join(os.path.dirname(__file__), "best.pt")
model = YOLO(model_path)

prev_time = time.perf_counter()


def process_frame(frame):
    global prev_time
    if frame is None:
        return None, "Waiting for webcam..."

    t_now = time.perf_counter()
    elapsed_time = t_now - prev_time
    prev_time = t_now
    fps = np.round(1 / elapsed_time, 3) if elapsed_time > 0 else 30.0

    # Gradio provides RGB frames; convert to BGR for OpenCV/YOLO
    bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    bgr_frame = cv2.flip(bgr_frame, 1)

    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    frame_size = (bgr_frame.shape[1], bgr_frame.shape[0])
    gray_3ch = np.stack([gray, gray, gray], axis=2)

    alerts = []

    # 1. MediaPipe Face, Eye & Head Pose Detection
    lms = Detector.process(gray_3ch).multi_face_landmarks
    if lms:
        landmarks = get_landmarks(lms)
        Eye_det.show_eye_keypoints(color_frame=bgr_frame, landmarks=landmarks, frame_size=frame_size)
        ear = Eye_det.get_EAR(frame=gray_3ch, landmarks=landmarks)
        tired, perclos_score = Scorer.get_PERCLOS(t_now, fps, ear)
        gaze = Eye_det.get_Gaze_Score(frame=gray_3ch, landmarks=landmarks, frame_size=frame_size)

        frame_det, roll, pitch, yaw = Head_pose.get_pose(
            frame=bgr_frame, landmarks=landmarks, frame_size=frame_size
        )

        asleep, looking_away, distracted = Scorer.eval_scores(
            t_now=t_now,
            ear_score=ear,
            gaze_score=gaze,
            head_roll=roll,
            head_pitch=pitch,
            head_yaw=yaw,
        )

        if asleep:
            alerts.append("⚠️ ASLEEP DETECTED")
        if distracted:
            alerts.append("⚠️ DISTRACTED")
        if looking_away:
            alerts.append("⚠️ LOOKING AWAY")

    # 2. YOLO Phone / Object Detection
    try:
        results = model(bgr_frame, imgsz=640, verbose=False)
        for r in results:
            for obj in r.boxes:
                x1, y1, x2, y2 = obj.xyxy[0].cpu().numpy().astype(int)
                conf = float(obj.conf[0].cpu().numpy())
                cls = int(obj.cls[0].cpu().numpy())
                label = model.names[cls]

                cv2.rectangle(bgr_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.putText(
                    bgr_frame,
                    f"{label} {conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

                if label.lower() in ["phone", "cell phone", "mobile", "smartphone"]:
                    alerts.append("📱 PHONE DETECTED")
    except Exception as e:
        alerts.append(f"Model error: {e}")

    status_text = " | ".join(alerts) if alerts else "✅ Normal - Focused on Exam"

    # Draw status banner on the video frame
    cv2.putText(
        bgr_frame,
        status_text.replace("⚠️ ", "").replace("📱 ", "").replace("✅ ", ""),
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 255) if alerts else (0, 255, 0),
        2,
    )

    output_rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    return output_rgb, status_text


demo = gr.Interface(
    fn=process_frame,
    inputs=gr.Image(sources=["webcam"], streaming=True, label="Live Exam Camera"),
    outputs=[
        gr.Image(label="Live Monitoring Feed"),
        gr.Textbox(label="Exam Monitoring Status"),
    ],
    live=True,
    flagging_mode="never",
    title="AI Exam Monitoring System (YOLO + MediaPipe)",
    description="Allow webcam access to test live eye tracking, head pose estimation, and phone detection.",
)

if __name__ == "__main__":
    demo.launch()