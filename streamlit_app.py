import os
import sys
import time
import base64
import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from ultralytics import YOLO

sys.path.append(os.path.join(os.path.dirname(__file__), "driver_state_detection"))

from attention_scorer import AttentionScorer as AttScorer
from eye_detector import EyeDetector as EyeDet
from pose_estimation import HeadPoseEstimator as HeadPoseEst
from utils import get_landmarks

st.set_page_config(page_title="AI Exam Monitoring System", layout="centered")
st.title("AI Exam Monitoring System (YOLO + MediaPipe)")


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

mode = st.radio(
    "Select Monitoring Mode:",
    ["Live Camera Snap & Check", "Upload Video / Image Test"],
    horizontal=True,
)

if mode == "Live Camera Snap & Check":
    st.info("Click **Take Photo** below to capture a live webcam frame for instant YOLO + MediaPipe analysis.")
    img_file = st.camera_input("Webcam Feed")
    if img_file is not None:
        file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
        bgr_frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        bgr_frame = cv2.flip(bgr_frame, 1)

        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        frame_size = (bgr_frame.shape[1], bgr_frame.shape[0])
        gray_3ch = np.stack([gray, gray, gray], axis=2)

        alerts = []
        lms = Detector.process(gray_3ch).multi_face_landmarks
        if lms:
            landmarks = get_landmarks(lms)
            Eye_det.show_eye_keypoints(
                color_frame=bgr_frame, landmarks=landmarks, frame_size=frame_size
            )
            ear = Eye_det.get_EAR(frame=gray_3ch, landmarks=landmarks)
            frame_det, roll, pitch, yaw = Head_pose.get_pose(
                frame=bgr_frame, landmarks=landmarks, frame_size=frame_size
            )
            if ear < 0.15:
                alerts.append("ASLEEP / EYES CLOSED")
            if abs(yaw) > 25 or abs(pitch) > 20:
                alerts.append("LOOKING AWAY / DISTRACTED")
        else:
            alerts.append("NO FACE DETECTED")

        results = model(bgr_frame, imgsz=320, conf=0.15, verbose=False)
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

        st.image(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB), caption="Analyzed Frame", use_container_width=True)
        if alerts:
            st.error("🚨 " + " | ".join(alerts))
        else:
            st.success("✅ Normal - Focused on Exam")

else:
    uploaded = st.file_uploader("Upload a short exam video (.mp4) or image (.jpg/.png) to test live processing", type=["mp4", "avi", "mov", "jpg", "jpeg", "png"])
    if uploaded is not None:
        if uploaded.type.startswith("image"):
            file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
            bgr_frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            results = model(bgr_frame, imgsz=640, conf=0.15, verbose=False)
            for r in results:
                for obj in r.boxes:
                    x1, y1, x2, y2 = obj.xyxy[0].cpu().numpy().astype(int)
                    conf = float(obj.conf[0].cpu().numpy())
                    label = str(model.names[int(obj.cls[0].cpu().numpy())])
                    cv2.rectangle(bgr_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    cv2.putText(bgr_frame, f"{label} {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            st.image(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB), use_container_width=True)
        else:
            import tempfile
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded.read())
            cap = cv2.VideoCapture(tfile.name)
            stframe = st.empty()
            status_box = st.empty()
            prev_t = time.perf_counter()
            while cap.isOpened():
                ret, bgr_frame = cap.read()
                if not ret:
                    break
                t_now = time.perf_counter()
                fps = 1.0 / max(t_now - prev_t, 1e-3)
                prev_t = t_now
                gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
                frame_size = (bgr_frame.shape[1], bgr_frame.shape[0])
                gray_3ch = np.stack([gray, gray, gray], axis=2)
                alerts = []
                lms = Detector.process(gray_3ch).multi_face_landmarks
                if lms:
                    landmarks = get_landmarks(lms)
                    Eye_det.show_eye_keypoints(color_frame=bgr_frame, landmarks=landmarks, frame_size=frame_size)
                    ear = Eye_det.get_EAR(frame=gray_3ch, landmarks=landmarks)
                    Scorer.get_PERCLOS(t_now, fps, ear)
                    gaze = Eye_det.get_Gaze_Score(frame=gray_3ch, landmarks=landmarks, frame_size=frame_size)
                    _, roll, pitch, yaw = Head_pose.get_pose(frame=bgr_frame, landmarks=landmarks, frame_size=frame_size)
                    asleep, looking_away, distracted = Scorer.eval_scores(t_now, ear, gaze, roll, pitch, yaw)
                    if asleep: alerts.append("ASLEEP")
                    if distracted: alerts.append("DISTRACTED")
                    if looking_away: alerts.append("LOOKING AWAY")
                results = model(bgr_frame, imgsz=320, conf=0.15, verbose=False)
                for r in results:
                    for obj in r.boxes:
                        x1, y1, x2, y2 = obj.xyxy[0].cpu().numpy().astype(int)
                        conf = float(obj.conf[0].cpu().numpy())
                        label = str(model.names[int(obj.cls[0].cpu().numpy())])
                        cv2.rectangle(bgr_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                        cv2.putText(bgr_frame, f"{label} {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        if any(k in label.lower() for k in ["phone", "mobile", "cell", "device"]):
                            alerts.append(f"PHONE DETECTED ({label})")
                stframe.image(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                if alerts:
                    status_box.error("🚨 " + " | ".join(alerts))
                else:
                    status_box.success("✅ Normal - Focused on Exam")
            cap.release()