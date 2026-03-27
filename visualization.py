import cv2
import matplotlib.pyplot as plt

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

BAR_ORDER = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def draw_face_result(frame, x, y, w, h, emotion, confidence, scores):
    color = COLOR_MAP.get(emotion, (0, 255, 0))

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    label = f"{emotion} ({confidence:.1f}%)"
    cv2.putText(
        frame,
        label,
        (x, max(25, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

    chart_x = min(x + w + 10, frame.shape[1] - 140)
    chart_y = y
    bar_width_max = 100
    bar_height = 12
    spacing = 4

    chart_height = len(BAR_ORDER) * (bar_height + spacing) + 10
    chart_width = 130
    cv2.rectangle(
        frame,
        (chart_x - 5, chart_y - 5),
        (chart_x + chart_width, chart_y + chart_height),
        (40, 40, 40),
        -1
    )

    for i, emo in enumerate(BAR_ORDER):
        score = float(scores.get(emo, 0.0))
        score = max(0.0, min(score, 100.0))

        top = chart_y + i * (bar_height + spacing)
        bar_len = int((score / 100.0) * bar_width_max)

        cv2.putText(
            frame,
            emo[:3],
            (chart_x, top + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1
        )

        cv2.rectangle(
            frame,
            (chart_x + 28, top),
            (chart_x + 28 + bar_width_max, top + bar_height),
            (80, 80, 80),
            -1
        )

        cv2.rectangle(
            frame,
            (chart_x + 28, top),
            (chart_x + 28 + bar_len, top + bar_height),
            COLOR_MAP.get(emo, (200, 200, 200)),
            -1
        )

    return frame


def save_summary_figure(face_image, scores, predicted_emotion, save_path):
    emotions = list(scores.keys())
    values = [scores[e] for e in emotions]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    if len(face_image.shape) == 3:
        face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
    else:
        face_rgb = face_image

    axes[0].imshow(face_rgb)
    axes[0].set_title(f"Predicted: {predicted_emotion}")
    axes[0].axis("off")

    axes[1].bar(emotions, values)
    axes[1].set_title("Emotion Scores")
    axes[1].set_ylabel("Confidence")
    axes[1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()