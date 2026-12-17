# 🎯 YOLO Smart Object Detection

An interactive computer vision application built using **Python, YOLO11, Streamlit, OpenCV, and Plotly** to detect objects in images and webcam streams.

The application provides image detection, batch processing, visual analytics, and downloadable detection reports through a user-friendly dashboard.

## 🚀 Features

- **YOLO11 Object Detection** – Detect objects using the YOLO11 Nano model.
- **Image Upload** – Upload JPG, JPEG, and PNG images for detection.
- **Batch Image Detection** – Process multiple images in one session.
- **Confidence Threshold Control** – Adjust detection confidence using an interactive slider.
- **Bounding Box Visualization** – Display detected objects with labels and confidence scores.
- **Detection Summary** – View detected object names and confidence values.
- **Download Annotated Images** – Export detected images as JPG files.
- **CSV Report Export** – Download detection results for further analysis.
- **Analytics Dashboard** – Visualize object frequency and confidence scores using Plotly charts.
- **Real-Time Webcam Detection** – Detect objects through a webcam and display FPS.

## 🛠️ Technologies Used

- Python
- YOLO11 (Ultralytics)
- Streamlit
- OpenCV
- NumPy
- Pandas
- Plotly
- Pillow

## 📂 Project Files

- `app.py` – Streamlit image detection and analytics application
- `webcam_detection.py` – Real-time webcam object detection
- `requirements.txt` – Python package dependencies
- `yolo11n.pt` – YOLO11 Nano model weights (downloaded automatically on first use if missing)

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOLO_Smart_Object_Detection.git
```

### 2. Navigate to the project folder

```bash
cd YOLO_Smart_Object_Detection
```

### 3. Install dependencies

```bash
py -m pip install -r requirements.txt
```

## ▶️ Run the Streamlit Application

```bash
py -m streamlit run app.py
```

The application will open in your browser.

Upload one or more images, adjust the confidence threshold, and click the detection button to view results.

## 🎥 Run Webcam Detection

```bash
py webcam_detection.py
```

The webcam will open and detect objects in real time.

Press **Q** to close the webcam window.

## 📊 Analytics

The application provides:

- Total images processed
- Total objects detected
- Unique detected object classes
- Average confidence score
- Most frequently detected object
- Object frequency bar chart
- Individual detection confidence chart
- Downloadable CSV analytics report

## 🧠 Model Information

This project uses **YOLO11 Nano (`yolo11n.pt`)**, a lightweight object detection model from Ultralytics.

The model supports detection of objects from its pretrained classes. Detection accuracy depends on the image content, model capabilities, and confidence threshold.

## 📌 Learning Outcomes

Through this project, I practiced:

- Computer Vision fundamentals
- Object detection using pretrained deep learning models
- Bounding box and confidence score interpretation
- Image processing using OpenCV and NumPy
- Building interactive applications using Streamlit
- Batch processing and data handling using Pandas
- Visual analytics using Plotly
- Real-time webcam processing
- Building an end-to-end computer vision portfolio project

## 👩‍💻 Author

**Swathi Nindra**

Aspiring Data Analyst | Python | SQL | Pandas | Machine Learning | Computer Vision

GitHub: https://github.com/nindraswathi25-cmyk

---

*Built as a hands-on Computer Vision and Machine Learning portfolio project.*
