import cv2

def preprocess_image(img, size=(640, 480)):
    if img is None:
        raise ValueError("Input image is None")

    img = cv2.resize(img, size)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    return gray