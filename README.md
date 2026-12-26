# Hand Gesture Recognition System

A beginner-friendly, real-time **Hand Gesture Recognition System** built with **Python 3.11**, **OpenCV**, **MediaPipe**, and **NumPy**. It uses your laptop webcam to detect one hand, draw 21 hand landmarks and connections, and classify basic hand gestures using simple geometric rules (no ML training required).

## Project Structure

```text
HandGestureAI/
├── main.py            # Main real-time webcam & gesture recognition script
├── requirements.txt   # Required Python packages
└── README.md          # Setup, usage, and troubleshooting guide
```

## 1. Python Installation

This project targets **Python 3.11**.

1. Download Python 3.11 from [python.org](https://www.python.org/downloads/).
2. During installation on Windows, check **"Add Python to PATH"**.
3. Verify your installation in a terminal:
   ```bash
   python --version
   ```
   *(On Windows, you can also use `py -3.11 --version` if multiple Python versions are installed.)*

## 2. Virtual Environment Setup

Navigate into the `HandGestureAI` folder and create a virtual environment:

**Windows (PowerShell / Command Prompt):**
```bash
cd HandGestureAI
py -3.11 -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
cd HandGestureAI
python3.11 -m venv .venv
source .venv/bin/activate
```

## 3. Library Installation

With your virtual environment activated, install the dependencies:

```bash
pip install -r requirements.txt
```

## 4. How to Run the Application

Run the main script:

```bash
python main.py
```

- A webcam window will open automatically.
- Hold one hand in front of the camera to see the 21 landmarks and the recognized gesture at the top of the screen.
- When no hand is visible, **"No hand detected"** is shown.
- Press **`Q`** on your keyboard to close the application.

## 5. Supported Gestures & How to Test Them

| Gesture | How to Perform It |
| --- | --- |
| **Closed fist** | Curl all five fingers and thumb into a fist. |
| **One finger** | Extend only your index finger upright; keep other fingers curled. |
| **Two fingers** | Extend your index and middle fingers (peace sign); keep others curled. |
| **Three fingers** | Extend your index, middle, and ring fingers; keep pinky and thumb curled. |
| **Four fingers** | Extend index, middle, ring, and pinky fingers; tuck your thumb in. |
| **Open palm (five fingers)** | Spread all five fingers open facing the camera. |
| **Thumbs up** | Make a fist with your thumb pointing straight up. |

## Troubleshooting

- **"Error: Could not open the webcam."**
  - Close other applications that may be using the camera (Zoom, Teams, browser tabs, Camera app).
  - Check Windows **Settings → Privacy & security → Camera** to ensure desktop apps have camera permission.
  - If you have multiple cameras, try changing `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` in `main.py`.
- **MediaPipe installation fails on newer Python versions (3.13+)**
  - MediaPipe wheels are built for specific Python versions. Make sure you create your virtual environment with **Python 3.11**.
- **Gesture flickers or misreads**
  - Ensure good, even lighting and keep your palm facing the camera at a comfortable distance (about 30–60 cm).
