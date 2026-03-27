import cv2
from preprocessing import preprocess_image
from detection import detect_faces

# Load your test image
img = cv2.imread("test_face.jpg")
# Preprocess it first (use a larger size for detection)
processed = preprocess_image(img, size=(640, 480))

# Try 3 different Scale Factors (This is the 'Tuning' part)
test_scales = [1.1, 1.3, 1.5]

for s in test_scales:
    faces = detect_faces(processed, s_factor=s)
    print(f"Testing ScaleFactor {s}: Found {len(faces)} face(s)")

    # Draw a box for visual confirmation
    display_img = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
    for (x, y, w, h) in faces:
        cv2.rectangle(display_img, (x, y), (x + w, y + h), (255, 0, 0), 2)

    cv2.imshow(f"Scale Factor {s}", display_img)
    cv2.waitKey(1000)  # Show each for 1 second

cv2.destroyAllWindows()