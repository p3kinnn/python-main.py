import os
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from visualization import save_summary_figure

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score

from preprocessing import preprocess_image
from detection import detect_faces
from emotion_classifier import classify_emotion, EMOTIONS

VALID_LABELS = EMOTIONS


def get_true_label(filename):
    lower_name = filename.lower()
    for label in VALID_LABELS:
        if lower_name.startswith(label + "_"):
            return label
    return None


def run_batch_analysis():
    dataset_path = "sample_dataset"
    results_path = "results"

    os.makedirs(results_path, exist_ok=True)

    rows = []

    for filename in sorted(os.listdir(dataset_path)):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        true_label = get_true_label(filename)
        if true_label is None:
            print(f"Skipping {filename} (wrong filename format)")
            continue

        image_path = os.path.join(dataset_path, filename)
        image = cv2.imread(image_path)

        if image is None:
            print(f"Could not read {filename}")
            continue

        resized_image = cv2.resize(image, (640, 480))
        processed = preprocess_image(resized_image, size=(640, 480))
        faces = detect_faces(processed, s_factor=1.1, min_n=4)

        predicted_label = "no_face"
        confidence = 0.0
        detected_faces = len(faces)

        if len(faces) > 0:
            x, y, w, h = faces[0]
            face_roi = resized_image[y:y + h, x:x + w]

            if face_roi.size != 0:
                predicted_label, confidence, scores = classify_emotion(face_roi, use_history=False)
                summary_path = os.path.join(results_path, f"{os.path.splitext(filename)[0]}_summary.png")
                save_summary_figure(face_roi, scores, predicted_label, summary_path)

        rows.append({
            "filename": filename,
            "true_label": true_label,
            "predicted_label": predicted_label,
            "confidence": confidence,
            "detected_faces": detected_faces
        })

    if len(rows) == 0:
        print("No valid images found in sample_dataset.")
        print("Make sure filenames look like: happy_1.jpg, sad_1.png, neutral_1.jpg")
        return

    df = pd.DataFrame(
        rows,
        columns=["filename", "true_label", "predicted_label", "confidence", "detected_faces"]
    )

    csv_path = os.path.join(results_path, "results.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved CSV to {csv_path}")

    valid_df = df[df["predicted_label"].isin(VALID_LABELS)]

    if len(valid_df) == 0:
        print("No valid predictions for accuracy/confusion matrix.")
        return

    y_true = valid_df["true_label"]
    y_pred = valid_df["predicted_label"]

    accuracy = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {accuracy:.2f}")

    for label in VALID_LABELS:
        class_df = valid_df[valid_df["true_label"] == label]
        if len(class_df) > 0:
            class_acc = accuracy_score(class_df["true_label"], class_df["predicted_label"])
            print(f"{label} accuracy: {class_acc:.2f}")

    cm = confusion_matrix(y_true, y_pred, labels=VALID_LABELS)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=VALID_LABELS)

    fig, ax = plt.subplots(figsize=(8, 8))
    disp.plot(ax=ax, colorbar=False)
    plt.title("Confusion Matrix")
    plt.tight_layout()

    cm_path = os.path.join(results_path, "confusion_matrix.png")
    plt.savefig(cm_path)
    plt.close()

    print(f"Saved confusion matrix to {cm_path}")


if __name__ == "__main__":
    run_batch_analysis()