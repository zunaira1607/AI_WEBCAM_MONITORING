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
<img width="945" height="384" alt="sv5" src="https://github.com/user-attachments/assets/e603f576-aa30-4145-a44a-e1c89d3e48ad" />
<img width="925" height="340" alt="sv4PNG" src="https://github.com/user-attachments/assets/ff5cd4a3-7780-4458-9887-e850d4499d95" />
<img width="698" height="384" alt="sv3" src="https://github.com/user-attachments/assets/dc66ae65-c5e3-420b-aafe-1af6322d63db" />
<img width="936" height="311" alt="sv2" src="https://github.com/user-attachments/assets/c02c2f2e-2250-4d01-8379-3c32f2640291" />
<img width="927" height="354" alt="SV1" src="https://github.com/user-attachments/assets/e836cf38-42f8-4540-87c6-8ea54af74b49" />

