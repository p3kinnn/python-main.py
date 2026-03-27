import cv2

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

def detect_faces(img, s_factor=1.1, min_n=4):
    if img is None:
        raise ValueError("Input image is None")

    faces = face_cascade.detectMultiScale(
        img,
        scaleFactor=s_factor,
        minNeighbors=min_n,
        minSize=(30, 30)
    )

    return faces