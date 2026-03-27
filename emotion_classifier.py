from collections import deque
from deepface import DeepFace

EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
history = deque(maxlen=7)


def reset_history():
    history.clear()


def classify_emotion(face_image, use_history=True):
    if face_image is None or face_image.size == 0:
        return "error", 0.0, {emotion: 0.0 for emotion in EMOTIONS}

    try:
        result = DeepFace.analyze(
            img_path=face_image,
            actions=["emotion"],
            enforce_detection=False,
            detector_backend="opencv",
            silent=True
        )

        if isinstance(result, list):
            result = result[0]

        emotion_scores = result.get("emotion", {})
        dominant_emotion = result.get("dominant_emotion", "error")
        confidence = float(emotion_scores.get(dominant_emotion, 0.0))

        for emotion in EMOTIONS:
            if emotion not in emotion_scores:
                emotion_scores[emotion] = 0.0

        if use_history:
            history.append(dominant_emotion)
            dominant_emotion = max(set(history), key=history.count)

        confidence = float(emotion_scores.get(dominant_emotion, confidence))

        return dominant_emotion, confidence, emotion_scores

    except Exception:
        return "error", 0.0, {emotion: 0.0 for emotion in EMOTIONS}