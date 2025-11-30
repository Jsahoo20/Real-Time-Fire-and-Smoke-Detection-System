# Fire and Smoke Detection System using YOLOv8

## Overview
This project performs real-time fire and smoke detection using a video feed such as a webcam or an IP surveillance camera. The system uses a custom trained YOLOv8 model (.pt file) to detect hazards and displays on-screen alerts when fire or smoke is consistently detected for multiple frames. This helps avoid false alarms caused by noise in a single frame.

## Features
- Real-time detection of fire and smoke
- Support for custom YOLOv8 model
- Multi-frame confirmation logic to reduce false detections
- Optional preprocessing for better performance in low-light conditions
- Works with both USB webcams and RTSP security cameras

## How It Works
1. Video frame is captured from the camera
2. YOLOv8 model performs detection on each frame
3. If fire or smoke is detected in consecutive frames, alert is triggered
4. Bounding boxes and confidence scores are displayed on the video

## Technologies Used
- Python
- YOLOv8 (Ultralytics)
- OpenCV
- Torch
- NumPy

## Project Structure
```

FireDetection/
│
├── fireModel.pt           # Trained YOLO model
├── smoke_detection.py     # Main real-time detection script
├── requirements.txt       # Dependency list
└── README.md              # Documentation

````

## Installation and Setup

### Create virtual environment
```bash
python -m venv .venv
````

Activate:

```
.\.venv\Scripts\activate   (Windows)
```

### Install dependencies

```bash
pip install -r requirements.txt
```

## Usage

Run the detection system:

```bash
python smoke_detection.py
```

Press `q` key to exit.

## Configuration Options in Code

| Variable              | Description                     |
| --------------------- | ------------------------------- |
| CAMERA_SOURCE         | Webcam index or RTSP URL        |
| CONFIDENCE_THRESHOLD  | Minimum confidence score        |
| MULTI_FRAME_STABILITY | Frames needed to confirm hazard |
| ENABLE_PREPROCESSING  | Improves detection in low light |

### Example RTSP camera usage:

```python
CAMERA_SOURCE = "rtsp://admin:password@192.168.1.5:554/stream"
```

## Output

The output window shows:

* Fire/Smoke location in frame with bounding boxes
* Confidence score of detection
* Live FPS
* Warning overlay if hazard persists

## Future Improvements

* Audio alarm support
* Integration with remote monitoring systems over 5G
* Heat-map based risk scoring

## License

This project is for academic and research purposes related to fire-safety and surveillance. 

````