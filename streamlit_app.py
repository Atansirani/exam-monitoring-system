import os
import sys
import time
import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from camera_input_live import camera_input_live
from ultralytics import YOLO

sys.path.append(os.path.join(os.path.dirname(__file__), "driver_state_detection"))

from attention_scorer import AttentionScorer as AttScorer
from eye_detector import EyeDetector as EyeDet
from pose_estimation import HeadPoseEstimator as HeadPoseEst
from utils import get_landmarks

st.set_page_config(page_title="AI Exam Monitoring System", layout="centered")
st.title("AI Exam Monitoring System (YOLO + MediaPipe)")
st.write("Continuous live monitoring — allow webcam access below (no manual clicking required).")


@st.cache_resource
def load_models():
    model_path = os.path.join(os.path.dirname(__file__), "best.pt")
    yolo_model = YOLO(model_path)
    detector = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        refine_landmarks=True,
    )
    eye_det = EyeDet(show_processing=False)
    head_pose = HeadPoseEst(show_axis=True, camera_matrix=None, dist_coeffs=None)
    scorer = AttScorer(
        t_now=time.perf_counter(),
        ear_thresh=0.15,
        gaze_time_thresh=1.5,
        roll_thresh=25,
        pitch_thresh=20,
        yaw_thresh=25,
        ear_time_thresh=1.5,
        gaze_thresh=0.2,
        pose_time_thresh=1.5,
        verbose=False,
    )
    return yolo_model, detector, eye_det, head_pose, scorer


model, Detector, Eye_det, Head_pose, Scorer = load_models()

if "prev_time" not in st.session_state:
    st.session_state.prev_time = time.perf_counter()

# Automatically captures live webcam frames every 500ms without clicking
image = camera_input_live(debounce=500, show_controls=True)

if image is not None:
    file_bytes = np.asarray(bytearray(image.getvalue()), dtype=np.uint8)
    bgr_frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    bgr_frame = cv2.flip(bgr_frame, 1)

    t_now = time.perf_counter()
    elapsed_time = t_now - st.session_state.prev_time
    st.session_state.prev_time = t_now
    fps = np.round(1 / elapsed_time, 3) if elapsed_time > 0 else 2.0

    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    frame_size = (bgr_frame.shape[1], bgr_frame.shape[0])
    gray_3ch = np.stack([gray, gray, gray], axis=2)

    alerts = []

    # 1. MediaPipe Face, Eye & Head Pose Detection
    lms = Detector.process(gray_3ch).multi_face_landmarks
    if lms:
        landmarks = get_landmarks(lms)
        Eye_det.show_eye_keypoints(
            color_frame=bgr_frame, landmarks=landmarks, frame_size=frame_size
        )
        ear = Eye_det.get_EAR(frame=gray_3ch, landmarks=landmarks)
        tired, perclos_score = Scorer.get_PERCLOS(t_now, fps, ear)
        gaze = Eye_det.get_Gaze_Score(
            frame=gray_3ch, landmarks=landmarks, frame_size=frame_size
        )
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
            alerts.append("ASLEEP DETECTED")
        if distracted:
            alerts.append("DISTRACTED")
        if looking_away:
            alerts.append("LOOKING AWAY")
    else:
        alerts.append("NO FACE DETECTED")

    # 2. YOLO Phone / Object Detection
    results = model(bgr_frame, imgsz=640, conf=0.15, verbose=False)
    for r in results:
        for obj in r.boxes:
            x1, y1, x2, y2 = obj.xyxy[0].cpu().numpy().astype(int)
            conf = float(obj.conf[0].cpu().numpy())
            cls = int(obj.cls[0].cpu().numpy())
            label = str(model.names[cls])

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

            if any(k in label.lower() for k in ["phone", "mobile", "cell", "device"]):
                alerts.append(f"PHONE DETECTED ({label})")

    rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    st.image(rgb_frame, caption="Live Monitoring Feed", use_container_width=True)

    if alerts:
        for alert in alerts:
            st.error(f"🚨 {alert}")
    else:
        st.success("✅ Normal - Focused on Exam")