# 🎵 AI Music Generator

An AI-powered music generation application built with Python and Deep Learning. It uses an LSTM-based neural network to generate original musical sequences from MIDI data and provides an interactive web dashboard for music generation and playback.

## ✨ Features

- **AI Music Generation:** Generate original music using an LSTM-based deep learning model.
- **MIDI Processing:** Process musical notes, chords, and timing information from MIDI files.
- **Multiple Genres:** Support for genres such as Classical, Jazz, Ambient, Electronic, and Lo-fi.
- **Custom Music Controls:** Configure mood, instrument, tempo, sequence length, and generation settings.
- **Interactive Music Studio:** Generate and preview music through a web-based dashboard.
- **Piano Roll Visualization:** View generated musical notes through an interactive piano roll.
- **Audio Playback:** Listen to generated tracks directly in the application.
- **Export Options:** Export generated music in MIDI and WAV formats.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras, PyTorch |
| Numerical Computing | NumPy |
| MIDI Processing | Music21, Mido |
| Backend | FastAPI, Uvicorn |
| Data Validation | Pydantic |
| Frontend | HTML, CSS, JavaScript |
| Audio Playback | Web Audio API |

## 📁 Project Structure

```text
ai-music-generator/
│
├── app.py
├── train.py
├── generate.py
├── config.py
├── requirements.txt
│
├── src/
│   ├── dataset.py
│   ├── preprocess.py
│   ├── model.py
│   ├── trainer.py
│   ├── generator.py
│   ├── audio_export.py
│   └── job_manager.py
│
├── frontend/
│   ├── index.html
│   ├── css/
│   └── js/
│
├── models/
├── outputs/
└── README.md
```

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/majish-sp/ai-music-generator.git
cd ai-music-generator
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## 🚀 Run the Application

Start the application using:

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:8000
```

## 🎼 How It Works

1. Load built-in MIDI data or upload custom MIDI files.
2. Preprocess the musical data into sequences.
3. Train the LSTM-based deep learning model.
4. Select the preferred genre and generation settings.
5. Generate a new musical sequence.
6. Preview the generated music using the interactive dashboard.
7. Export the generated track as a MIDI or WAV file.

## 🧠 Model Architecture

The project uses a stacked LSTM neural network to learn musical patterns and generate new sequences.

The architecture includes:
- Embedding Layer
- Spatial Dropout
- Multiple LSTM Layers
- Layer Normalization
- Dropout
- Output Layer

## 🎧 Output

The application supports:
- Interactive music playback
- Piano Roll visualization
- MIDI file export
- WAV audio export

## 🎯 Project Objective

The objective of this project is to explore the application of Artificial Intelligence and Deep Learning in music generation by developing a system capable of learning musical patterns and generating original compositions.

## 👨‍💻 Author

**Majish SP**

B.Tech Computer Science and Engineering Student

GitHub: [@majish-sp](https://github.com/majish-sp)

---

*Developed as part of the CodeAlpha Internship Project.*