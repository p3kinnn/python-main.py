# Facial Emotion Recognition

This project detects and classifies human emotions using a webcam and image dataset.

## Features
- Real-time emotion detection (webcam)
- Batch analysis on dataset
- Emotion classification using DeepFace
- Visualization (bar charts + confusion matrix)
- CSV results export

## Installation

```bash
pip install -r requirements.txt
```

## Run Webcam Mode

```bash
python main.py
```

Press:
- Q to quit  
- S to save screenshot  

## Run Batch Analysis

```bash
python batch_analysis.py
```

## Results

Results will be saved in the `results/` folder:
- results.csv  
- confusion_matrix.png  
- summary images  

## Dataset Format

Images must be named like:

```text
happy_1.jpg
sad_2.png
neutral_3.jpg
```

## Notes

- Model uses DeepFace, so accuracy depends on lighting and face visibility  
- Works better on real human faces than cartoon images  