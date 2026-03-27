import cv2
from preprocessing import preprocess_image

# Load any image you have
img = cv2.imread("test_face.jpg")

if img is None:
    print("Error: Could not find test_face.jpg")
else:
    processed = preprocess_image(img)
    cv2.imshow("Original", img)
    cv2.imshow("A1 Processed (Grayscale + CLAHE)", processed)
    cv2.waitKey(0)
    cv2.destroyAllWindows()