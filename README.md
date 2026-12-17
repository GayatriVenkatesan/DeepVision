🐾 DeepVision – CNN-Based Animal Classification System with Real-Time Inference Monitoring.

An image-based animal classification system that uses a Convolutional Neural Network (CNN) to identify and classify animal images into four categories: Hare, Chimpanzee, Fish, and Crow.

DeepVision combines deep learning with a web-based interface to provide an interactive animal image classification experience.

---

📌 Project Overview

DeepVision is a deep learning-based image classification project developed using PyTorch.

The system uses a custom-built CNN architecture to extract visual features from input images and predict the corresponding animal category.

The application integrates:
- CNN Model: For image classification.
- FastAPI: For backend API development and model inference.
- React + Vite: For the frontend user interface.
- PyTorch: For building and running the deep learning model.
- Docker: For application containerization.
- Locust: For performance and load testing.

---

 🎯 Key Features

- **Four-Class Classification:** Identifies Bird, Cat, Dog, and Fish images.
- **Custom CNN Architecture:** Uses convolutional layers to learn visual patterns from images.
- **Model Inference:** Loads trained model weights to generate predictions.
- **REST API:** Uses FastAPI to connect the frontend with the classification model.
- **Interactive Frontend:** Provides a React-based user interface.
- **Inference Scheduling:** Includes an inference scheduling component in the backend.
- **Performance Testing:** Supports load testing using Locust.
- **Containerization:** Includes a Dockerfile for container-based deployment.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python, JavaScript |
| Deep Learning | PyTorch |
| Model Architecture | Custom CNN |
| Backend | FastAPI |
| Frontend | React, Vite |
| API Server | Uvicorn |
| Performance Testing | Locust |
| Containerization | Docker |
| Version Control | Git, GitHub |

---

## 🏗️ System Architecture

The application follows a frontend-backend-model architecture.

```text
             USER
               |
               v
       REACT FRONTEND
               |
               v
         FASTAPI BACKEND
               |
               v
       IMAGE PREPROCESSING
               |
               v
        TRAINED CNN MODEL
               |
               v
       IMAGE CLASSIFICATION
               |
               v
       PREDICTED CATEGORY
               |
               v
        RESULT TO FRONTEND
```

### Workflow

1. The user provides an animal image through the frontend.
2. The frontend communicates with the FastAPI backend.
3. The backend processes the input image.
4. The trained CNN model extracts image features and performs classification.
5. The model predicts one of the four animal categories.
6. The prediction result is returned to the frontend.

---

## 🧠 CNN Model

DeepVision uses a custom Convolutional Neural Network (CNN) implemented using PyTorch.

CNNs are particularly useful for image classification because they can automatically learn visual features such as:

- Edges
- Shapes
- Textures
- Patterns
- Higher-level image features

These learned features help the model distinguish between different animal categories.

**Selected trained model:**

`animal_cnn_v2_best_accuracy.pth`

This checkpoint contains the trained model weights used by the prediction service.

---

## 📂 Project Structure

```text
DeepVision/
│
├── backend/
│   └── app/
│       ├── routes/
│       │   └── prediction.py
│       ├── schemas/
│       ├── services/
│       │   ├── inference_scheduler.py
│       │   └── prediction_service.py
│       └── main.py
│
├── frontend/
│   ├── public/
│   │   └── animals/
│   └── src/
│       ├── assets/
│       ├── App.jsx
│       ├── App.css
│       ├── index.css
│       └── main.jsx
│
├── animal_cnn_v2_best_accuracy.pth
├── model.py
├── train.py
├── predict.py
├── dataset_loader.py
├── prepare_dataset.py
├── download_dataset.py
├── evaluate_model.py
├── test_model.py
├── locustfile.py
├── Dockerfile
├── requirements.txt
└── .gitignore
```

---

## ⚙️ Installation and Setup

### Prerequisites

Make sure you have installed:

- Python 3.10 or later
- Node.js and npm
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/GayatriVenkatesan/DeepVision.git
```

### 2. Navigate to the Project

```bash
cd DeepVision
```

### 3. Set Up the Python Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**

```powershell
.venv\Scripts\activate
```

### 4. Install Backend Dependencies

```bash
pip install -r backend/requirements.txt
```

### 5. Start the Backend

```bash
cd backend
uvicorn app.main:app --reload
```

The FastAPI server will start locally.

### 6. Set Up the Frontend

Open another terminal:

```bash
cd frontend
npm install
```

### 7. Start the Frontend

```bash
npm run dev
```

Open the local URL displayed in the terminal to access the application.

---

## 🧪 Testing and Evaluation

The project includes scripts for model evaluation and testing.

| File | Purpose |
|---|---|
| `evaluate_model.py` | Evaluates model predictions |
| `test_model.py` | Supports model testing |
| `locustfile.py` | Defines load-testing scenarios |
| `predict.py` | Performs image prediction |

Locust can be used to evaluate how the application behaves under simulated user load.

---

## 🚀 Future Enhancements

- Expand the classification system with additional animal categories.
- Improve model performance through better dataset quality and augmentation.
- Explore GPU-based inference optimization.
- Improve inference scheduling and batch processing.
- Add model performance monitoring.
- Deploy the application to a cloud platform.

---

