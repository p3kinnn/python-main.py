import cv2
import time
from preprocessing import preprocess_image
from detection import detect_faces


def start_webcam():
    cap = cv2.VideoCapture(0)
    prev_time = 0
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret: break

        # Get original dimensions
        h_orig, w_orig = frame.shape[:2]

        frame_count += 1

        # Step A3: Process every 5th frame for speed
        if frame_count % 5 == 0:
            # We resize to 640x480 for detection
            det_w, det_h = 640, 480
            processed = preprocess_image(frame, size=(det_w, det_h))
            faces = detect_faces(processed, s_factor=1.1)

            # COORDINATE FIX: Scale the box back to original size
            for (x, y, w, h) in faces:
                # Calculate scale ratios
                sx = w_orig / det_w
                sy = h_orig / det_h

                # Scale coordinates
                nx, ny, nw, nh = int(x * sx), int(y * sy), int(w * sx), int(h * sy)

                # Draw the corrected box
                cv2.rectangle(frame, (nx, ny), (nx + nw, ny + nh), (0, 255, 0), 2)

        # Step A3: FPS Counter
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Partner A - Fixed Alignment", frame)

        # Step A3: Hotkeys
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break  # Quit
        elif key == ord('s'):  # Screenshot
            cv2.imwrite("aligned_face.jpg", frame)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    start_webcam()