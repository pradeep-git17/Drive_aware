# DriveAware - System Architecture

## Overview

DriveAware is a real-time traffic sign detection system built with a modular architecture combining deep learning, web technologies, and audio feedback systems.

---

## System Architecture Diagram (Mermaid)

```mermaid
graph TB
    subgraph "Client Layer (Frontend)"
        A[Web Browser] --> B[HTML/CSS/JavaScript]
        B --> C[User Interface]
        C --> D[Hero Section]
        C --> E[Features Section]
        C --> F[Demo Section]
        C --> G[FAQ Section]
        F --> H[Video Feed Display]
        F --> I[Control Panel]
        F --> J[Detection Display]
        F --> K[History Log]
    end

    subgraph "Communication Layer"
        L[HTTP/HTTPS]
        M[AJAX Polling]
        N[MJPEG Streaming]
    end

    subgraph "Application Layer (Backend)"
        O[Flask Web Server]
        O --> P[Route Handlers]
        P --> Q[/ - Home]
        P --> R[/start_camera]
        P --> S[/stop_camera]
        P --> T[/video]
        P --> U[/labels]
        P --> V[/set_conf]
        P --> W[/set_fps]
        O --> X[Session Management]
        O --> Y[Authentication]
    end

    subgraph "Processing Layer"
        Z[Camera Manager]
        Z --> AA[OpenCV VideoCapture]
        AA --> AB[Frame Capture]
        AB --> AC[Frame Preprocessing]
        AC --> AD[YOLO Inference Engine]
        AD --> AE[YOLOv8 Model]
        AE --> AF[Detection Results]
        AF --> AG[Bounding Boxes]
        AF --> AH[Confidence Scores]
        AF --> AI[Class Labels]
    end

    subgraph "Audio Layer"
        AJ[Audio Alert System]
        AJ --> AK[Detection Queue]
        AK --> AL[Cooldown Manager]
        AL --> AM[Audio Playback Worker]
        AM --> AN[Pre-generated Audio Files]
        AM --> AO[pyttsx3 TTS Engine]
    end

    subgraph "Data Layer"
        AP[Model Weights]
        AP --> AQ[yolov8s.pt]
        AP --> AR[yolov8m.pt]
        AP --> AS[yolov8n.pt]
        AT[Configuration]
        AT --> AU[data.yaml]
        AT --> AV[Class Names]
        AW[Dataset]
        AW --> AX[train/ images]
        AW --> AY[valid/ images]
        AW --> AZ[test/ images]
        AW --> BA[labels/]
    end

    subgraph "Storage Layer"
        BB[Static Assets]
        BB --> BC[style.css]
        BB --> BD[bg.jpg]
        BB --> BE[audio/*.wav]
        BF[Templates]
        BF --> BG[index.html]
    end

    %% Connections
    B -->|HTTP Requests| L
    L --> O
    B -->|Poll /labels| M
    M --> U
    B -->|Stream| N
    N --> T

    R --> Z
    S --> Z
    T --> Z
    U --> AF
    V --> AD
    W --> AD

    Z --> AB
    AD --> AE
    AE --> AP

    AF --> AJ
    AJ --> AN

    O --> BB
    O --> BF

    style A fill:#e1f5ff
    style O fill:#fff4e1
    style AE fill:#ffe1e1
    style AJ fill:#f0e1ff
    style AP fill:#e1ffe1
```

---

## Detailed Architecture Diagram (Mermaid - Flowchart)

```mermaid
flowchart LR
    subgraph Client["Client Browser"]
        UI[User Interface]
        JS[JavaScript]
        HTML[HTML/CSS]
    end

    subgraph WebServer["Flask Web Server"]
        Routes[Route Handlers]
        Auth[Authentication]
        Session[Session Manager]
    end

    subgraph Camera["Camera Module"]
        CV[OpenCV]
        Capture[Video Capture]
        Stream[MJPEG Streamer]
    end

    subgraph AI["AI Detection Engine"]
        YOLO[YOLOv8 Model]
        Inference[Inference Pipeline]
        Preprocess[Image Preprocessing]
    end

    subgraph Audio["Audio System"]
        Queue[Audio Queue]
        Cooldown[Cooldown Timer]
        TTS[Text-to-Speech]
        Player[Audio Player]
    end

    subgraph Data["Data Storage"]
        Models[(Model Weights)]
        Assets[(Static Files)]
        Config[(Configuration)]
    end

    UI -->|HTTP Request| Routes
    Routes -->|Response| UI
    JS -->|Poll /labels| Routes
    JS -->|Control| Routes

    Routes --> Auth
    Routes --> Session
    Routes -->|Start/Stop| Capture
    Routes -->|Stream| Stream

    Capture --> CV
    CV -->|Frames| Preprocess
    Preprocess --> Inference
    Inference --> YOLO
    YOLO -->|Detections| Routes

    YOLO -->|Sign Detected| Queue
    Queue --> Cooldown
    Cooldown -->|Ready| Player
    Player --> TTS

    YOLO -.->|Load| Models
    Routes -.->|Serve| Assets
    YOLO -.->|Config| Config

    style Client fill:#e3f2fd
    style WebServer fill:#fff3e0
    style Camera fill:#f3e5f5
    style AI fill:#ffebee
    style Audio fill:#e8f5e9
    style Data fill:#fce4ec
```

---

## Component Architecture (Mermaid - Class Diagram)

```mermaid
classDiagram
    class FlaskApp {
        +app: Flask
        +camera: VideoCapture
        +model: YOLO
        +conf_threshold: float
        +inference_fps: int
        +start_camera()
        +stop_camera()
        +generate_frames()
        +get_labels()
        +set_confidence()
        +set_fps()
    }

    class YOLODetector {
        +model_path: str
        +confidence: float
        +device: str
        +load_model()
        +predict()
        +process_results()
    }

    class CameraManager {
        +capture: VideoCapture
        +is_running: bool
        +lock: Lock
        +start()
        +stop()
        +read_frame()
        +release()
    }

    class AudioAlertSystem {
        +voice_enabled: bool
        +cooldown_ms: int
        +last_played: dict
        +audio_queue: list
        +enqueue()
        +play_worker()
        +check_cooldown()
    }

    class WebInterface {
        +templates: HTML
        +static_files: CSS/JS
        +render_page()
        +handle_login()
        +handle_logout()
    }

    class DataManager {
        +dataset_path: str
        +model_weights: str
        +config: yaml
        +load_config()
        +get_class_names()
    }

    FlaskApp --> YOLODetector
    FlaskApp --> CameraManager
    FlaskApp --> AudioAlertSystem
    FlaskApp --> WebInterface
    YOLODetector --> DataManager
    WebInterface --> AudioAlertSystem
```

---

## Data Flow Diagram

```mermaid
graph LR
    A[User] -->|Login| B[Web Browser]
    B -->|Start Camera| C[Flask Server]
    C -->|Initialize| D[OpenCV Camera]
    D -->|Capture Frame| E[Frame Buffer]
    E -->|Preprocess| F[Resize & Normalize]
    F -->|Inference| G[YOLOv8 Model]
    G -->|Detections| H{Confidence > Threshold?}
    H -->|Yes| I[Extract Results]
    H -->|No| E
    I -->|Bounding Boxes| J[Annotate Frame]
    I -->|Labels| K[Detection Display]
    I -->|Class Name| L[Audio Queue]
    J -->|MJPEG| M[Video Stream]
    M -->|Display| B
    K -->|JSON| B
    L -->|Play Audio| N[Speaker]
    N -->|Alert| A

    style A fill:#4CAF50
    style G fill:#FF5722
    style L fill:#2196F3
```

---

## Deployment Architecture

```mermaid
graph TB
    subgraph "User Device"
        A[Web Browser]
        B[Camera/Webcam]
        C[Speakers]
    end

    subgraph "Local Server"
        D[Flask Application]
        D --> E[Port 5000]
        D --> F[Python 3.11]
        D --> G[Virtual Environment]
    end

    subgraph "Application Components"
        H[Web Server]
        I[AI Engine]
        J[Camera Handler]
        K[Audio System]
    end

    subgraph "Dependencies"
        L[ultralytics]
        M[opencv-python]
        N[flask]
        O[pyttsx3]
    end

    subgraph "Assets"
        P[Model Files]
        Q[Audio Files]
        R[Static Resources]
        S[Templates]
    end

    A -->|HTTP/HTTPS| E
    B -->|Video Input| J
    C -->|Audio Output| K

    D --> H
    D --> I
    D --> J
    D --> K

    I --> L
    J --> M
    H --> N
    K --> O

    I --> P
    K --> Q
    H --> R
    H --> S

    style A fill:#bbdefb
    style D fill:#fff9c4
    style I fill:#ffccbc
```

---

## ASCII Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                          CLIENT LAYER                                │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │  Web Browser (Chrome/Firefox/Edge)                            │   │
│  │  ┌────────────┐  ┌──────────┐  ┌──────────┐  ┌───────────┐  │   │
│  │  │   Hero     │  │ Features │  │   Demo   │  │    FAQ    │  │   │
│  │  │  Section   │  │ Section  │  │ Section  │  │  Section  │  │   │
│  │  └────────────┘  └──────────┘  └──────────┘  └───────────┘  │   │
│  │       │               │              │              │         │   │
│  │       └───────────────┴──────────────┴──────────────┘         │   │
│  │                          │                                    │   │
│  │                 ┌────────▼──────────┐                         │   │
│  │                 │  JavaScript       │                         │   │
│  │                 │  - AJAX Polling   │                         │   │
│  │                 │  - Event Handlers │                         │   │
│  │                 │  - Audio Queue    │                         │   │
│  │                 └────────┬──────────┘                         │   │
│  └──────────────────────────┼────────────────────────────────────┘   │
└────────────────────────────┼──────────────────────────────────────────┘
                             │
                    ┌────────▼─────────┐
                    │  HTTP/HTTPS      │
                    │  MJPEG Streaming │
                    └────────┬─────────┘
                             │
┌────────────────────────────▼──────────────────────────────────────────┐
│                      APPLICATION LAYER                                │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │              Flask Web Server (Python)                        │   │
│  │  ┌──────────────────────────────────────────────────────┐    │   │
│  │  │  Routes:  /  /start_camera  /stop_camera  /video     │    │   │
│  │  │           /labels  /set_conf  /set_fps               │    │   │
│  │  └──────────────────────────────────────────────────────┘    │   │
│  │         │                                                     │   │
│  │  ┌──────▼─────────┐        ┌──────────────┐                 │   │
│  │  │ Authentication │        │   Session    │                 │   │
│  │  │   Manager      │        │   Manager    │                 │   │
│  │  └────────────────┘        └──────────────┘                 │   │
│  └───────────────┬──────────────────────────────────────────────┘   │
└──────────────────┼────────────────────────────────────────────────────┘
                   │
        ┌──────────┴──────────┐
        │                     │
┌───────▼──────┐    ┌─────────▼────────┐
│   CAMERA     │    │   AI DETECTION   │
│   MODULE     │    │     ENGINE       │
│              │    │                  │
│  OpenCV      │    │   YOLOv8 Model   │
│  VideoCapture│───▶│   - Inference    │
│  - Capture   │    │   - Processing   │
│  - Stream    │    │   - Detection    │
└──────┬───────┘    └────────┬─────────┘
       │                     │
       │            ┌────────▼─────────┐
       │            │   Detection      │
       │            │   Results        │
       │            │  - Boxes         │
       │            │  - Labels        │
       │            │  - Confidence    │
       │            └────────┬─────────┘
       │                     │
       │         ┌───────────┴───────────┐
       │         │                       │
       │    ┌────▼──────┐         ┌──────▼─────┐
       │    │  Annotate │         │   Audio    │
       │    │   Frame   │         │   Alert    │
       │    └────┬──────┘         │   System   │
       │         │                │            │
       └─────────┤                │  - Queue   │
                 │                │  - Cooldown│
          ┌──────▼──────┐         │  - TTS     │
          │   Stream    │         └──────┬─────┘
          │   to Client │                │
          └─────────────┘         ┌──────▼──────┐
                                  │   Speaker   │
                                  │   Output    │
                                  └─────────────┘
┌─────────────────────────────────────────────────────────────────────┐
│                           DATA LAYER                                │
│  ┌────────────────┐  ┌─────────────┐  ┌──────────────────────┐    │
│  │ Model Weights  │  │   Dataset   │  │  Static Assets       │    │
│  │ - yolov8s.pt   │  │  - train/   │  │  - style.css         │    │
│  │ - yolov8m.pt   │  │  - valid/   │  │  - bg.jpg            │    │
│  │ - yolov8n.pt   │  │  - test/    │  │  - audio/*.wav       │    │
│  └────────────────┘  └─────────────┘  └──────────────────────┘    │
│                                                                     │
│  ┌────────────────┐  ┌─────────────────────────────────────────┐  │
│  │ Configuration  │  │        Templates                        │  │
│  │ - data.yaml    │  │        - index.html                     │  │
│  │ - class names  │  │                                         │  │
│  └────────────────┘  └─────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Technology Stack Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                    DriveAware Tech Stack                     │
└─────────────────────────────────────────────────────────────┘

Frontend Layer:
    ├── HTML5
    ├── CSS3 (Minimal Design)
    ├── JavaScript (ES6+)
    └── Google Fonts (Montserrat, Lato)

Backend Framework:
    ├── Flask 2.3.3
    │   ├── Jinja2 Templates
    │   ├── Werkzeug
    │   └── Session Management

AI/ML Components:
    ├── Ultralytics YOLOv8
    │   ├── PyTorch Backend
    │   ├── CUDA Support (Optional)
    │   └── ONNX Export
    └── Model Variants
        ├── YOLOv8n (Nano - 6.2MB)
        ├── YOLOv8s (Small - 22MB)
        └── YOLOv8m (Medium - 52MB)

Computer Vision:
    ├── OpenCV 4.8.1
    │   ├── VideoCapture
    │   ├── Frame Processing
    │   └── MJPEG Streaming
    └── NumPy 1.24.3

Audio System:
    ├── pyttsx3 2.90
    │   ├── SAPI5 (Windows)
    │   ├── espeak (Linux)
    │   └── nsss (macOS)
    └── Pre-generated WAV files

Development Tools:
    ├── Python 3.11.4
    ├── Git (Version Control)
    ├── VS Code
    ├── Virtual Environment
    └── Pip Package Manager

Deployment:
    ├── Local Server (Development)
    ├── Port: 5000
    └── Localhost/0.0.0.0
```

---

## Sequence Diagram - Detection Flow

```mermaid
sequenceDiagram
    participant U as User
    participant B as Browser
    participant F as Flask Server
    participant C as Camera
    participant Y as YOLOv8
    participant A as Audio System

    U->>B: Click "Start Camera"
    B->>F: POST /start_camera
    F->>C: Initialize VideoCapture
    C-->>F: Camera Ready
    F-->>B: {status: ok}
    B-->>U: Show "Running" status

    loop Every Frame
        C->>F: Capture Frame
        F->>Y: Inference Request
        Y->>Y: Process Image
        Y-->>F: Detections List
        F->>F: Annotate Frame
        F->>B: Stream MJPEG
        B-->>U: Display Video
    end

    loop Polling (250ms)
        B->>F: GET /labels
        F-->>B: {detections: [...], ts: ...}
        B->>B: Check Cooldown
        alt New Detection
            B->>A: Enqueue Audio
            A->>A: Play Voice Alert
            A-->>U: Audio Output
            B->>B: Update Detection Display
            B->>B: Add to History
            B-->>U: Show Detection
        end
    end

    U->>B: Click "Stop Camera"
    B->>F: POST /stop_camera
    F->>C: Release Camera
    C-->>F: Camera Released
    F-->>B: {status: ok}
    B-->>U: Show "Stopped" status
```

---

## How to Create Professional Diagrams

### Option 1: Using Draw.io (diagrams.net)

1. Visit https://app.diagrams.net/
2. Choose "Blank Diagram"
3. Use these components:
   - **Rectangles** for modules/components
   - **Cylinders** for databases/storage
   - **Rounded rectangles** for processes
   - **Arrows** for data flow
   - **Swimlanes** for layers
4. Color scheme:
   - Frontend: Light Blue (#E3F2FD)
   - Backend: Light Orange (#FFF3E0)
   - AI/ML: Light Red (#FFEBEE)
   - Audio: Light Green (#E8F5E9)
   - Data: Light Purple (#F3E5F5)

### Option 2: Using Lucidchart

1. Visit https://www.lucidchart.com/
2. Template: "System Architecture" or "Network Diagram"
3. Import shapes: AWS, Azure, or standard flowchart
4. Export as PNG/SVG/PDF

### Option 3: Using Microsoft PowerPoint/Visio

1. Open PowerPoint
2. Insert > SmartArt > Hierarchy/Process
3. Use shapes from Insert > Shapes
4. Add icons from Insert > Icons
5. Export as high-resolution image

### Option 4: Using Python (Graphviz/Diagrams)

```python
from diagrams import Diagram, Cluster
from diagrams.onprem.client import Client
from diagrams.onprem.compute import Server
from diagrams.programming.framework import Flask
from diagrams.custom import Custom

with Diagram("DriveAware Architecture", show=False):
    user = Client("User Browser")

    with Cluster("Backend"):
        flask = Flask("Flask Server")

    with Cluster("AI Engine"):
        yolo = Custom("YOLOv8", "./yolo_icon.png")

    user >> flask >> yolo
```

---

## Rendering Instructions

### For GitHub/GitLab

- Mermaid diagrams render automatically in `.md` files
- Preview in GitHub: Just push the file

### For Documentation Sites

- **Docusaurus**: Supports Mermaid with plugin
- **MkDocs**: Use `pymdown-extensions`
- **Sphinx**: Use `sphinxcontrib-mermaid`

### For VS Code

- Install extension: "Markdown Preview Mermaid Support"
- Preview: Ctrl+Shift+V (Windows) or Cmd+Shift+V (Mac)

### Export as Image

1. Visit: https://mermaid.live/
2. Paste Mermaid code
3. Click "Export" > PNG/SVG/PDF

---

## Quick Reference

| Component     | Technology           | Purpose          |
| ------------- | -------------------- | ---------------- |
| Frontend      | HTML/CSS/JS          | User Interface   |
| Backend       | Flask (Python)       | Web Server & API |
| AI Engine     | YOLOv8 (Ultralytics) | Object Detection |
| Camera        | OpenCV               | Video Capture    |
| Audio         | pyttsx3              | Voice Alerts     |
| Storage       | File System          | Models & Assets  |
| Communication | HTTP/MJPEG           | Client-Server    |
