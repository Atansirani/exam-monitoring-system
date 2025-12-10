import time
import pprint
import cv2
import mediapipe as mp
import numpy as np
import winsound
import base64

from attention_scorer import AttentionScorer as AttScorer
from eye_detector import EyeDetector as EyeDet
from parser import get_args
from pose_estimation import HeadPoseEstimator as HeadPoseEst
from utils import get_landmarks, load_camera_parameters

# NEW — local YOLO model
from ultralytics import YOLO


def main():
    args = get_args()

    if not cv2.useOptimized():
        try:
            cv2.setUseOptimized(True)
        except:
            print("OpenCV optimization could not be set to True, the script may be slower than expected")

    if args.camera_params:
        camera_matrix, dist_coeffs = load_camera_parameters(args.camera_params)
    else:
        camera_matrix, dist_coeffs = None, None

    if args.verbose:
        print("Arguments and Parameters used:\n")
        pprint.pp(vars(args), indent=4)
        print("\nCamera Matrix:")
        pprint.pp(camera_matrix, indent=4)
        print("\nDistortion Coefficients:")
        pprint.pp(dist_coeffs, indent=4)
        print("\n")

    Detector = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        refine_landmarks=True,
    )

    Eye_det = EyeDet(show_processing=args.show_eye_proc)
    Head_pose = HeadPoseEst(
        show_axis=args.show_axis, camera_matrix=camera_matrix, dist_coeffs=dist_coeffs
    )

    prev_time = time.perf_counter()
    fps = 0.0

    t_now = time.perf_counter()
    Scorer = AttScorer(
        t_now=t_now,
        ear_thresh=args.ear_thresh,
        gaze_time_thresh=args.gaze_time_thresh,
        roll_thresh=args.roll_thresh,
        pitch_thresh=args.pitch_thresh,
        yaw_thresh=args.yaw_thresh,
        ear_time_thresh=args.ear_time_thresh,
        gaze_thresh=args.gaze_thresh,
        pose_time_thresh=args.pose_time_thresh,
        verbose=args.verbose,
    )

    # LOAD LOCAL YOLO MODEL
    model = YOLO(r"C:\Users\ASHISH\Downloads\Driver-State-Detection\best.pt")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Cannot open camera")
        exit()

    while True:
        t_now = time.perf_counter()
        elapsed_time = t_now - prev_time
        prev_time = t_now

        if elapsed_time > 0:
            fps = np.round(1 / elapsed_time, 3)

        ret, frame = cap.read()
        if not ret:
            print("Can't receive frame from camera/stream end")
            break

        if args.camera == 0:
            frame = cv2.flip(frame, 2)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_size = frame.shape[1], frame.shape[0]
        gray = np.expand_dims(gray, axis=2)
        gray = np.concatenate([gray, gray, gray], axis=2)
        lms = Detector.process(gray).multi_face_landmarks

        if lms:
            landmarks = get_landmarks(lms)

            Eye_det.show_eye_keypoints(color_frame=frame, landmarks=landmarks, frame_size=frame_size)
            ear = Eye_det.get_EAR(frame=gray, landmarks=landmarks)
            tired, perclos_score = Scorer.get_PERCLOS(t_now, fps, ear)

            gaze = Eye_det.get_Gaze_Score(frame=gray, landmarks=landmarks, frame_size=frame_size)

            frame_det, roll, pitch, yaw = Head_pose.get_pose(
                frame=frame,
                landmarks=landmarks,
                frame_size=frame_size
            )

            asleep, looking_away, distracted = Scorer.eval_scores(
                t_now=t_now,
                ear_score=ear,
                gaze_score=gaze,
                head_roll=roll,
                head_pitch=pitch,
                head_yaw=yaw
            )

            # Alerts from attention scoring
            if asleep:
                print("Asleep")
            if distracted:
                print("Distracted")
            if looking_away:
                print("Looking away")

            if asleep or looking_away or distracted:
                winsound.Beep(1000, 1000)

        # -----------------------------
        # NEW LOCAL YOLO INFERENCE
        # -----------------------------
        try:
            results = model(frame, imgsz=640)

            for r in results:
                for obj in r.boxes:
                    x1, y1, x2, y2 = obj.xyxy[0].cpu().numpy().astype(int)
                    conf = obj.conf[0].cpu().numpy()
                    cls = int(obj.cls[0].cpu().numpy())
                    label = model.names[cls]

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    cv2.putText(frame, f"{label} {conf:.2f}",
                                (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 255, 0), 2)

                    # Phone detection trigger
                    if label.lower() in ["phone", "cell phone", "mobile", "smartphone"]:
                        print("distracted by phone usage")
                        winsound.Beep(1000, 1000)

        except Exception as e:
            print("Error during local model inference:", e)

        # Display the frame
        cv2.imshow("Press 'q' to terminate", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
