# Sign2Text 🤘🏻

Real-time American Sign Language (ASL) gesture-to-text web app using Flask, TensorFlow, MediaPipe, and Unity WebGL.

## Features
- Real-time ASL hand gesture recognition via webcam
- CNN model trained with TensorFlow/Keras for gesture classification
- MediaPipe for hand landmark detection
- Unity WebGL 3D avatar for visual feedback
- Text-to-speech output
- Multi-language translation support
- Live streaming via Flask-SocketIO

## Tech Stack
| Layer | Technology |
|-------|-----------|
| Backend | Python, Flask, Flask-SocketIO |
| ML Model | TensorFlow, Keras (CNN) |
| Hand Tracking | MediaPipe |
| Frontend | HTML, CSS, JavaScript |
| 3D Avatar | Unity WebGL |
| TTS | Google Text-to-Speech (gTTS) |

## Project Structure
```
sign2text/
├── app-py-Camera.py       # Main Flask app
├── train_cnn.py           # CNN model training script
├── collect_imgs.py        # Image data collection script
├── class_indices.json     # ASL class label mappings
├── requirements.txt       # Python dependencies
├── templates/
│   └── indexnew.html      # Frontend UI
└── static/
    └── UnityWebBuild/     # Unity WebGL build files
```

## Setup & Installation

1. Clone the repo
   ```bash
   git clone https://github.com/bomerchief/sign2text.git
   cd sign2text
   ```

2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

3. Add your trained model file (`.keras` or `.h5`) to the project root

4. Run the app
   ```bash
   python app-py-Camera.py
   ```

5. Open your browser at `http://localhost:5000`

## Requirements
- Python 3.8+
- Webcam
- See `requirements.txt` for full list of dependencies

## Notes
- Model files (`.keras`, `.h5`) are excluded from the repo due to size — train your own using `train_cnn.py`
- Use `collect_imgs.py` to collect training images for custom gestures

## License
MIT
