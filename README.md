# AI_WEBCAM_MONITORING
Detecting violence and non-violence actions
# SafeVision AI – Real-Time Violence Detection System

SafeVision AI is a computer vision project that uses deep learning to identify potential violent activities from live webcam video. It integrates an X3D-M model, YOLO person detection, an intelligent alert system, and an interactive Streamlit dashboard.

## Features
- Real-time webcam monitoring
- X3D-M based violence classification
- YOLO-based person detection
- Violence and non-violence prediction scores
- Automated alerts with cooldown
- Event history and monitoring dashboard

## Technologies
- Python
- PyTorch
- X3D-M
- YOLO
- OpenCV
- Streamlit
- NumPy and Pandas

## Live Demo
[Open SafeVision AI](https://safevisionaimonitoring.streamlit.app/)

## Run Locally

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

## Project Status
The real-time detection pipeline and dashboard have been implemented. Independent evaluation using a labelled test dataset and metrics such as accuracy, precision, recall, and F1-score are future improvements.

## Privacy
Webcam access requires user permission. Local inference can process video on the user's computer. Cloud-hosted processing may transmit video frames to the hosting server.

**Purpose:** An educational AI project exploring real-time video analysis and intelligent safety monitoring.

## Screenshots
![Dashboard Overview]()
