import cv2
import time

from preprocessing import preprocess_image
from detection import detect_faces
from emotion_classifier import classify_emotion, reset_history
from visualization import draw_face_result


COLOR_MAP = {
    "angry": (0, 0, 255),
    "disgust": (0, 100, 0),
    "fear": (128, 0, 128),
    "happy": (0, 255, 0),
    "sad": (255, 0, 0),
    "surprise": (0, 255, 255),
    "neutral": (255, 255, 255),
    "error": (100, 100, 100)
}


def run_webcam():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Could not open webcam.")
        return

    prev_time = time.time()
    frame_count = 0
    skip_frames = 5

    last_results = []

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Could not read frame.")
            break

        output = cv2.resize(frame, (640, 480))
        frame_count += 1

        # Анализируем не каждый кадр, а каждый 5-й
        if frame_count % skip_frames == 0:
            processed = preprocess_image(output, size=(640, 480))
            faces = detect_faces(processed, s_factor=1.1, min_n=4)

            current_results = []

            for (x, y, w, h) in faces:
                face_roi = output[y:y + h, x:x + w]

                if face_roi.size == 0:
                    continue

                emotion, confidence, scores = classify_emotion(face_roi, use_history=True)
                current_results.append((x, y, w, h, emotion, confidence, scores))

            last_results = current_results

        # Рисуем последние стабильные результаты
        for (x, y, w, h, emotion, confidence, scores) in last_results:
            draw_face_result(output, x, y, w, h, emotion, confidence, scores)

        current_time = time.time()
        delta = current_time - prev_time
        fps = 1 / delta if delta > 0 else 0
        prev_time = current_time

        cv2.putText(
            output,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.putText(
            output,
            "Q = quit | S = screenshot | R = reset",
            (10, 460),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow("Emotion Recognition Webcam", output)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            cv2.imwrite("results/webcam_screenshot.jpg", output)
            print("Saved to results/webcam_screenshot.jpg")
        elif key == ord("r"):
            reset_history()
            print("Emotion history reset.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam()