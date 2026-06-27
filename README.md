# 🚗 Driver Drowsiness Detection System

### Drive_Drowsie_Copilot

>An AI-powered real-time driver fatigue monitoring system using Computer Vision and Deep Learning.

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Flask](https://img.shields.io/badge/Flask-Web_App-black?logo=flask)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-green?logo=opencv)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep_Learning-orange?logo=tensorflow)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?logo=html5&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black)

</p>

---

## 📖 Overview

This project detects driver's drowsiness in real time using a webcam. It combines Computer Vision, Deep Learning, and facial landmark analysis to monitor eye closure, yawning, and fatigue indicators. When signs of drowsiness are detected, the system immediately alerts the driver with visual and audio warnings.

Project Demo

Real-time Driver Monitoring Dashboard
## 📸 Dashboard

![Dashboard](screenshots/dashboard.png)

✨ Features

    -> Real-time Face Detection

    -> Eye Aspect Ratio (EAR)

    -> Mouth Aspect Ratio (MAR)

    -> CNN Eye-State Classification

    -> PERCLOS Calculation

    -> Head Pose Estimation

    -> Driver Alert System

    -> Live Dashboard

    -> Event Logging

    -> Session Statistics

🎥 Working

    Webcam
      │
      ▼
    Face Detection
      │
      ▼
    Eye Landmark Detection
      │
      ▼
    CNN Eye Classification
      │
      ▼
    EAR + MAR + PERCLOS
      │
      ▼
    Fatigue Score
      │
      ▼
    Alert Generation

🛠 Tech Stack
Technology	          Purpose

Python	     -         Backend
Flask	     -        Web Server
OpenCV	     -     Image Processing
MediaPipe	 -      Face Landmarks
TensorFlow/Keras  -	 CNN Model
HTML/CSS	  -       Frontend
JavaScript	  -     Live Dashboard
Chart.js	  -        Graphs

📂 Project Structure
driver_drowsiness_detection
│
├── backend
│     ├── app.py
│     ├── detector.py
│
├── templates
│     └── index.html
│
├── static
│
├── training
│
├── models
│
├── results
│
├── requirements.txt
│
└── README.md

⚙ Installation

Clone Repository
git clone https://github.com/achintarchi-07/driver_drowsiness_detection.git

Create Virtual Environment
python -m venv venv

Activate

Windows
venv\Scripts\activate

Linux
source venv/bin/activate

Install Requirements
pip install -r requirements.txt

Run
python backend/app.py

Open
http://localhost:5000


📊 Model Performance
## Accuracy

![Accuracy](results/accuracy.png)

## Loss Curve

![Loss](results/loss.png)

## Confusion Matrix

![CM](results/confusion_matrix.png)

🧠 Detection Logic
Metric	             Purpose

 EAR	  -      Eye Closure Detection
 MAR	  -         Yawn Detection
 PERCLOS  -	    Fatigue Measurement
 Pitch	  -          Head Tilt
 Yaw      -  	   Head Rotation


🌍 Real World Applications

-Smart Vehicles
-Fleet Management
-Truck Driver Monitoring
-Mining Industry
-Public Transport
-Aviation Fatigue Detection


🚀 Future Scope

-Android Application
-Cloud Deployment
-Driver Authentication
-Night Vision Support
-GPS Integration
-SMS/Emergency Alert

👩‍💻 Author
Achint Archi Kaur

GitHub
https://github.com/achintarchi-07


⭐ Support

If you like this project,
⭐ Star this repository.