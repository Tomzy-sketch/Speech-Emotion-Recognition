🎙️ Speech Emotion Recognition (SER) Model

Internship Project — CODE Alpha | Machine Learning Track (June–August 2026)

A full end-to-end Deep Learning pipeline that recognizes human emotions (e.g., Happy, Sad, Angry, Fearful) from speech audio using signal processing techniques. The project covers audio data preprocessing, MFCC feature extraction, hybrid neural network training (CNN + LSTM), and submission-ready visualisations.

📌 Project Objective

Given a short audio clip of human speech, classify the underlying emotion expressed by the speaker into one of 8 distinct categories.

Property

Detail

Task

Multiclass Classification (8 Classes)

Target

Emotion → Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised

Dataset

RAVDESS Emotional Speech Audio — Kaggle

Best Model

Hybrid 1D-CNN + LSTM

Primary Metric

Accuracy & F1-Score

🗂️ Repository Structure

speech-emotion-recognition/
│
├── speech_emotion_recognition.py # Full DL pipeline (copy straight to Colab)
├── requirements.txt              # All Python dependencies
├── README.md                     # This file
│
└── images/
    ├── waveforms.png             # Audio waveform (Amplitude vs Time)
    ├── mel_spectrograms.png      # Mel-Spectrogram visualization
    ├── mfcc_features.png         # MFCCs extracted feature maps
    ├── model_accuracy_loss.png   # Training vs Validation curves
    └── confusion_matrix.png      # Emotion classification matrix


🧠 Models Trained

Architecture

Description

Purpose

1D-CNN

Convolutional Neural Network (1D)

Extracts local frequency patterns and spatial features from the audio signals.

LSTM

Long Short-Term Memory

Captures the temporal, sequence-based dependencies in speech over time.

Dense Layers

Fully Connected Network

Maps the extracted features to the final 8 distinct emotion categories.

🔑 Key Features Extracted

Waveforms — The raw amplitude of the audio signal over time.

Mel-Spectrograms — Visual representation of the spectrum of frequencies over time, converted to the Mel scale to mimic human hearing.

MFCCs (Mel-Frequency Cepstral Coefficients) — The core feature used for model training. 40 bands of MFCCs are extracted from each audio file, padded or truncated to exactly 150 timesteps, and transposed for sequence modeling.

⚙️ Pipeline Architecture

Data Ingestion (RAVDESS) → Audio Signal Processing (Librosa) → MFCC Feature Extraction & Padding → 
Label Encoding & One-Hot → 1D-CNN Feature Extraction → LSTM Sequence Modeling → Evaluation & Confusion Matrix


📊 Key Visuals

Audio Signal Analysis

MFCC Feature Extraction

Model Accuracy & Loss Curves

Emotion Confusion Matrix

🚀 How to Run (Google Colab)

Step 1 — Clone the repo

git clone [https://github.com/YOUR_USERNAME/speech-emotion-recognition.git](https://github.com/YOUR_USERNAME/speech-emotion-recognition.git)
cd speech-emotion-recognition


Step 2 — Install dependencies

!pip install -r requirements.txt


Step 3 — Download the dataset (Kaggle API)

from google.colab import files
!pip install kaggle
files.upload()  # Upload your kaggle.json API key
!mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
!kaggle datasets download -d uwrfkaggler/ravdess-emotional-speech-audio --unzip -p /content/dataset


Step 4 — Run the pipeline

Open speech_emotion_recognition.py in Colab, or run the cells sequentially if working in an .ipynb notebook. The script will automatically parse the unzipped /content/dataset folder.

📦 Dependencies

See requirements.txt. Core libraries:

tensorflow / keras — Deep learning architecture

librosa — Audio/Speech signal processing and feature extraction

scikit-learn — Label encoding, data splitting, and metrics

pandas / numpy — Array and data handling

matplotlib / seaborn — Signal and evaluation visualisation

resampy — Audio resampling dependency for Librosa

📈 Results Summary

Hybrid Model Success: The combination of 1D-CNN and LSTM effectively handles both the frequency patterns and the temporal nature of human speech.

Robust Feature Engineering: Standardized inputs using 40 MFCC bands padded to 150 timesteps.

Overfitting Prevention: Implemented EarlyStopping and ReduceLROnPlateau for dynamic learning rate adjustments.

Visual Output: Automatically generates publication-ready charts of audio signals and model performance.

👤 Author

Tomiwa
Mechanical Engineering Student | ML Engineer
CODE Alpha — Machine Learning Internship Track (2026)

📄 License

MIT License — free to use, modify, and distribute with attribution.