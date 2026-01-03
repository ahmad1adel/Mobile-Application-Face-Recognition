# 👤 Face Recognition Application

A comprehensive face recognition system built with **Flask** (backend) and **React Native + Expo** (mobile frontend). The application combines multiple deep learning models for accurate facial identification with support for masked and unmasked faces.

<div align="center">
  <img src="outputs%20images/1.jpeg" alt="Face Recognition Demo" width="700" height="auto" />
</div>

---

## 🌟 Features

- ✅ **Real-time Face Detection** - YOLOv8 Nano for fast, accurate face localization
- ✅ **Deep Face Embedding** - FaceNet (InceptionResnetV1) for 512-dimensional face representations
- ✅ **Advanced Feature Fusion** - Combines FaceNet embeddings with LBP texture features for improved accuracy
- ✅ **Masked Face Support** - Separate enrollment and matching for masked/unmasked face variants
- ✅ **Dynamic Person Enrollment** - Add new people to the database with 10+ sample images
- ✅ **Cross-Platform Mobile App** - iOS and Android support via React Native + Expo
- ✅ **Real-time Inference** - Low-latency face recognition on both device and server
- ✅ **Cosine Similarity Matching** - Robust similarity scoring for reliable identification

---

## 🏗️ Project Architecture

### System Overview

```
┌──────────────────────────────────────────────────────────────┐
│                    Mobile Application                         │
│         (React Native + Expo - iOS & Android)                │
├──────────────────────────────────────────────────────────────┤
│  • Image Capture/Selection (expo-image-picker)               │
│  • Face Recognition Interface (HomeScreen)                   │
│  • Person Enrollment Interface (AddPersonScreen)             │
│  • Axios HTTP Client with Adaptive Base URL                  │
└────────────────────┬─────────────────────────────────────────┘
                     │ HTTP/HTTPS
                     │ POST /recognize
                     │ POST /add-person
                     ↓
┌──────────────────────────────────────────────────────────────┐
│                    Flask Backend                              │
│              (Python 3.8+ with Deep Learning)                │
├──────────────────────────────────────────────────────────────┤
│  • Face Detection (YOLOv8 Nano)                               │
│  • Face Embedding Generation (FaceNet)                        │
│  • Feature Extraction (LBP)                                   │
│  • Feature Fusion (Concatenation + L2 Normalization)         │
│  • Identity Matching (Cosine Similarity)                      │
│  • Dynamic Database Management (Pickle Serialization)        │
└──────────────────────────────────────────────────────────────┘
```

<div align="center">
  <img src="outputs%20images/2.jpeg" alt="System Architecture" width="750" height="auto" />
</div>

### Face Recognition Pipeline

```
INPUT IMAGE
    │
    ├─→ [1] FACE DETECTION (YOLOv8 Nano)
    │       └─→ Locates face region, extracts ROI
    │
    ├─→ [2] FACE PREPROCESSING
    │       └─→ Resize to 160×160, normalize
    │
    ├─→ [3] DEEP EMBEDDING (FaceNet InceptionResnetV1)
    │       └─→ Generates 512-dimensional feature vector
    │
    ├─→ [4] TEXTURE FEATURES (LBP - Local Binary Pattern)
    │       └─→ Extracts upper face histogram (10 bins)
    │
    ├─→ [5] FEATURE FUSION
    │       └─→ Concatenate & L2-normalize (522-dim vector)
    │
    ├─→ [6] SIMILARITY MATCHING (Cosine Similarity)
    │       └─→ Compare against database embeddings
    │
    └─→ OUTPUT: Person ID + Confidence Score
```

<div align="center">
  <img src="outputs%20images/3.jpeg" alt="Face Recognition Pipeline" width="700" height="auto" />
</div>

### Directory Structure

```
FaceRecognitionApp/
│
├── FlaskProject/                      # Backend Server
│   ├── app.py                         # Flask application with API endpoints
│   ├── yolov8n.pt                     # YOLO model weights (optional local)
│   │
│   ├── data/
│   │   └── face_db.pkl                # Serialized face embeddings database
│   │
│   ├── src/
│   │   ├── detectors/
│   │   │   └── yolo_detector.py       # Face detection with YOLOv8
│   │   │
│   │   ├── embeddings/
│   │   │   └── facenet_embedder.py    # FaceNet embedding generation
│   │   │
│   │   ├── features/
│   │   │   ├── lbp.py                 # LBP feature extraction
│   │   │   └── fusion.py              # Feature fusion & normalization
│   │   │
│   │   ├── recognition/
│   │   │   └── recognize.py           # Cosine similarity & identification
│   │   │
│   │   ├── database/
│   │   │   ├── build_database.py      # Bulk DB creation from datasets
│   │   │   └── update_database.py     # Dynamic enrollment functions
│   │   │
│   │   └── utils/
│   │       └── image_utils.py         # Image processing utilities
│   │
│   ├── scripts/
│   │   ├── accuracy_only.py           # Model accuracy evaluation
│   │   ├── build_db_from_csv.py       # Batch DB construction
│   │   ├── inspect_debug_face.py      # Face debugging utilities
│   │   ├── inspect_misclassified.py   # Analysis of false positives
│   │   └── visualize_detection.py     # YOLO detection visualization
│   │
│   ├── static/
│   │   ├── css/
│   │   │   └── style.css              # Web interface styling (optional)
│   │   └── uploads/                   # Temporary upload directory
│   │
│   └── __pycache__/                   # Python compiled cache (auto-generated)
│
├── Mobile/                            # React Native Frontend
│   ├── App.js                         # Main app navigator
│   ├── app.json                       # Expo configuration
│   ├── package.json                   # Dependencies
│   ├── jsconfig.json                  # JavaScript configuration
│   │
│   ├── api/
│   │   └── client.js                  # Axios HTTP client
│   │
│   ├── components/
│   │   └── UploadButton.js            # Reusable upload button
│   │
│   ├── screens/
│   │   ├── HomeScreen.js              # Face recognition interface
│   │   └── AddPersonScreen.js         # Person enrollment (10+ images)
│   │
│   ├── android/                       # Android build configuration
│   │   ├── app/
│   │   │   ├── build.gradle
│   │   │   ├── debug.keystore
│   │   │   └── src/
│   │   │       └── main/
│   │   │           ├── AndroidManifest.xml
│   │   │           ├── java/
│   │   │           └── res/
│   │   └── gradle/
│   │
│   └── .expo/                         # Expo configuration cache
│
├── outputs images/                    # Sample output images
│   ├── 1.jpeg
│   ├── 2.jpeg
│   ├── 3.jpeg
│   ├── 4.jpeg                         # ⭐ Enrollment pipeline visualization
│   └── 5.jpeg
│
├── README.md                          # Project documentation (this file)
├── .gitignore                         # Git ignore configuration
└── evaulation.txt                     # Complete dependency inventory

```

---

## 📊 Technology Stack

### **Backend (Flask + Python)**

| Component | Library | Version | Purpose |
|-----------|---------|---------|---------|
| **Web Framework** | Flask | Latest | REST API server |
| **Face Detection** | YOLOv8 (ultralytics) | 8.x | Real-time face localization |
| **Face Embedding** | FaceNet (facenet-pytorch) | 0.2.2+ | 512-dim face representation |
| **Deep Learning** | PyTorch | 2.0+ | Neural network inference |
| **Image Processing** | OpenCV (cv2) | 4.x | Image I/O and preprocessing |
| **Feature Extraction** | scikit-image (skimage) | 0.20+ | LBP histogram computation |
| **Numerical Computing** | NumPy | 1.24+ | Vector/matrix operations |
| **Data Serialization** | Pickle | Built-in | Database persistence |

**Python Version:** 3.8+

### **Mobile (React Native + Expo)**

| Component | Library | Version | Purpose |
|-----------|---------|---------|---------|
| **Framework** | React Native | 0.81.5 | Cross-platform mobile development |
| **Build Tool** | Expo | ~54.0.25 | iOS & Android deployment |
| **HTTP Client** | Axios | ^1.13.2 | Server communication |
| **Image Picker** | expo-image-picker | ^17.0.8 | Camera/gallery access |
| **React** | React | 19.1.0 | UI component framework |

**Node.js Version:** 14+

---

## 🚀 Getting Started

### Prerequisites

#### Backend
- Python 3.8+
- pip (Python package manager)
- CUDA Toolkit 11.8+ (optional, for GPU acceleration)
- cuDNN 8.x (optional, for GPU support)
- RAM: 4GB minimum (8GB+ recommended)

#### Mobile
- Node.js 14+
- npm or yarn
- Android SDK 34+ (for Android builds)
- Xcode 14+ (for iOS development, macOS only)
- Expo CLI (installed via npm)

---

### ⚙️ Backend Setup

#### 1. Navigate to Flask Project Directory
```bash
cd FlaskProject
```

#### 2. Create Python Virtual Environment
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

#### 3. Install Python Dependencies
```bash
pip install --upgrade pip
pip install flask werkzeug opencv-python numpy torch torchvision facenet-pytorch ultralytics scikit-image
```

#### 4. Download YOLO Model (Optional)
The application will auto-download YOLOv8n on first run. To predownload:
```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n')"
```

#### 5. Create Data Directory
```bash
mkdir -p data
```

#### 6. Run Flask Server
```bash
python app.py
```

**Server will start at:** `http://0.0.0.0:5000`

---

### 📱 Mobile App Setup

#### 1. Navigate to Mobile Directory
```bash
cd Mobile
```

#### 2. Install Dependencies
```bash
npm install
# or
yarn install
```

#### 3. Run on Android (Emulator or Device)
```bash
npm run android
# or
npx expo run:android
```

#### 4. Run on iOS (macOS only)
```bash
npm run ios
# or
npx expo run:ios
```

#### 5. Development Server with Tunnel
```bash
npx expo start --tunnel
```

Then press `a` for Android or `i` for iOS in the terminal.

---

## 📡 API Documentation

### **Base URL**
- Local Development: `http://127.0.0.1:5000`
- Network: `http://{SERVER_IP}:5000`
- Tunnel (Remote): HTTPS URL from Expo

### **Endpoint 1: Face Recognition**

**Request:**
```http
POST /recognize
Content-Type: multipart/form-data

image: <JPEG/PNG file>
```

**cURL Example:**
```bash
curl -X POST http://127.0.0.1:5000/recognize \
  -F "image=@path/to/image.jpg"
```

**Response (Success):**
```json
{
  "success": true,
  "person": "John Doe",
  "confidence": 0.87,
  "is_masked": false,
  "processing_time": 1.23
}
```

**Response (Not Found):**
```json
{
  "success": true,
  "person": "Unknown",
  "confidence": 0.42,
  "is_masked": false,
  "processing_time": 1.15
}
```

**Response (Error):**
```json
{
  "success": false,
  "error": "Image is required"
}
```

**Status Codes:**
- `200 OK` - Recognition completed
- `400 Bad Request` - Missing or invalid image
- `500 Internal Server Error` - Server-side error

---

### **Endpoint 2: Add New Person**

**Request:**
```http
POST /add-person
Content-Type: multipart/form-data

name: <person_name>
images: <multiple JPEG/PNG files, minimum 10>
```

**cURL Example:**
```bash
curl -X POST http://127.0.0.1:5000/add-person \
  -F "name=John Doe" \
  -F "images=@image1.jpg" \
  -F "images=@image2.jpg" \
  -F "images=@image3.jpg" \
  ... (10+ images total)
```

**Response (Success):**
```json
{
  "success": true,
  "person": "John Doe",
  "count_added": 12,
  "message": "Successfully added 12 embeddings for John Doe"
}
```

**Response (Insufficient Images):**
```json
{
  "success": false,
  "error": "Need at least 10 images per person"
}
```

---

## 🧠 Machine Learning Models

### **1. Face Detection - YOLOv8 Nano**
- **Architecture:** YOLOv8 Nano (smallest variant)
- **Input:** RGB image (variable size)
- **Output:** Bounding boxes (x1, y1, x2, y2) + confidence scores
- **Performance:** ~10-20ms on CPU, <5ms on GPU
- **Model Size:** ~6.3 MB

### **2. Face Embedding - FaceNet (InceptionResnetV1)**
- **Architecture:** InceptionResnetV1 pre-trained on VGGFace2
- **Input:** 160×160 RGB face crop
- **Output:** 512-dimensional feature vector
- **Performance:** ~50-100ms on CPU, ~10ms on GPU
- **Model Size:** ~107 MB

### **3. Feature Extraction - LBP (Local Binary Pattern)**
- **Algorithm:** Uniform LBP with P=8 neighbors, R=1 radius
- **Input:** Upper half of 160×160 face (grayscale)
- **Output:** 10-bin histogram (normalized)
- **Performance:** <1ms (non-ML)

### **4. Feature Fusion**
- **Method:** Concatenation + L2 normalization
- **Input:** 512-dim FaceNet + 10-dim LBP = 522-dim combined
- **Output:** Unit-length 522-dimensional vector
- **Similarity Metric:** Cosine similarity (range: [-1, 1], typically [0, 1])
- **Decision Threshold:** 0.6 (configurable)

---

## 💾 Database Structure

### Face Database (`data/face_db.pkl`)

The database is a Python dictionary serialized with pickle:

```python
{
    "John Doe": [
        {"vec": np.ndarray([...]), "file": "path/to/image1.jpg"},
        {"vec": np.ndarray([...]), "file": "path/to/image2.jpg"},
        ...
    ],
    "Jane Smith": [
        {"vec": np.ndarray([...]), "file": "path/to/image3.jpg"},
        ...
    ]
}
```

**Key Features:**
- **vec:** 522-dimensional fused feature vector (float32)
- **file:** Original image file path (for reference/audit)
- **Multiple Entries:** Each person can have multiple embeddings
- **Masked/Unmasked Separation:** Automatically detected and stored separately
- **Persistence:** Binary pickle format (efficient serialization)

---

## 🎯 Workflow Examples

### **Recognition Workflow**

```
User (Mobile App)
    ↓
1. Capture/Select Photo
    ↓
2. Send to Backend via POST /recognize
    ↓
3. Backend Processing:
   ├─ Load image → RGB conversion
   ├─ Face Detection (YOLOv8) → Extract face crop
   ├─ FaceNet Embedding → 512-dim vector
   ├─ LBP Features → 10-dim histogram
   ├─ Feature Fusion → 522-dim vector
   ├─ Cosine Similarity → Match vs. database
   └─ Return top match + confidence
    ↓
4. Display Result: "John Doe - 87% confidence"
```

### **Enrollment Workflow** ⭐ (Image 4 shows this process)

```
User (Mobile App)
    ↓
1. Select "Add New Person"
    ↓
2. Enter Person Name
    ↓
3. Capture/Select 10+ Photos
   (From camera or gallery)
    ↓
4. Send to Backend via POST /add-person
    ↓
5. Backend Processing for Each Image:
   ├─ Load image → RGB conversion
   ├─ Detect face (YOLOv8)
   ├─ Extract face crop (160×160)
   ├─ Generate embedding (FaceNet) → 512-dim
   ├─ Extract LBP features → 10-dim histogram
   ├─ Fuse features → 522-dim vector
   └─ Store in database
    ↓
6. Save Updated Database (data/face_db.pkl)
    ↓
7. Response: "Successfully added 12 embeddings"
    ↓
8. Future Recognition Matches Against New Person
```

<div align="center">
  <img src="outputs%20images/4.jpeg" alt="Enrollment Pipeline - Training New People" width="700" height="auto" />
  <p><strong>📌 Enrollment Pipeline: New people are trained with 10+ images and authorized in the database</strong></p>
</div>

---

## 📈 Performance Metrics

### Processing Speed

| Component | CPU (ms) | GPU (ms) |
|-----------|----------|----------|
| Face Detection (YOLO) | 50-100 | 10-20 |
| FaceNet Embedding | 50-100 | 10-20 |
| LBP Extraction | <1 | <1 |
| Feature Fusion | <1 | <1 |
| Similarity Matching | <1 | <1 |
| **Total Time** | **100-200** | **20-40** |

### Accuracy Features

- **Multi-feature fusion** (embeddings + texture)
- **Masked/unmasked separation** for better accuracy
- **Configurable similarity threshold** (default: 0.6)
- **Multiple embeddings per person** for robust matching

<div align="center">
  <img src="outputs%20images/5.jpeg" alt="Performance Results and Metrics" width="750" height="auto" />
  <p><strong>📊 Performance Metrics: CPU vs GPU Processing Times</strong></p>
</div>

## 🔒 Security & Privacy

- **Local Processing:** Optional - can run entirely on-device
- **Model Privacy:** Pre-trained public models (no custom training data exposure)
- **Database Encryption:** Implement pickle encryption for production
- **Image Cleanup:** Uploaded images can be auto-deleted after processing
- **HTTPS Support:** Use ngrok or nginx reverse proxy for secure connections

---

## 🐛 Troubleshooting

### Backend Issues

#### Import Errors
```bash
# Reinstall all dependencies
pip install --force-reinstall -r requirements.txt
```

#### CUDA/GPU Issues
```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Force CPU mode
set CUDA_VISIBLE_DEVICES=-1  # Windows
export CUDA_VISIBLE_DEVICES=-1  # Linux/macOS
```

#### Model Download Fails
```bash
# Manually download YOLO model
python -c "from ultralytics import YOLO; YOLO('yolov8n')"

# Check model cache
# On Windows: C:\Users\<username>\.yolo\models\
# On Linux/macOS: ~/.yolo/models/
```

### Mobile Issues

#### Expo Connection
```bash
# Check server connectivity
npx expo start --tunnel  # Use tunnel for remote connections

# Reset Expo cache
rm -rf .expo/
npm install
```

#### Image Picker Issues
```bash
# Ensure permissions in android/app/src/main/AndroidManifest.xml
# <uses-permission android:name="android.permission.CAMERA" />
# <uses-permission android:name="android.permission.READ_EXTERNAL_STORAGE" />
```

---

## 📚 References

### Research Papers
- **FaceNet:** [Schroff et al., 2015](https://arxiv.org/abs/1503.03832) - Facenet: A unified embedding for face recognition and clustering
- **YOLOv8:** [Ultralytics](https://docs.ultralytics.com/) - YOLOv8 detection architecture
- **LBP:** [Ojala et al., 2002](https://ieeexplore.ieee.org/document/1010745) - Local binary patterns

### Useful Resources
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Ultralytics YOLO Docs](https://docs.ultralytics.com/)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [React Native Documentation](https://reactnative.dev/)
- [Expo Documentation](https://docs.expo.dev/)

---

## 📝 License

This project is provided as-is for educational and research purposes.

---

## 👨‍💻 Author & Contributors

Developed as a comprehensive face recognition solution combining state-of-the-art deep learning models with mobile accessibility.

---

## 📞 Support

For issues, questions, or improvements:
1. Check the **Troubleshooting** section above
2. Review the `evaulation.txt` for detailed dependency information
3. Inspect server logs for backend errors
4. Check mobile console for frontend errors (Expo debugger)

---

**Last Updated:** January 2026  
**Project Status:** Active Development  
**Python Version:** 3.8+  
**Node.js Version:** 14+
