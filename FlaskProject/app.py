from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import os
import cv2
import numpy as np
import pickle
import time
from src.database.update_database import load_face_db, save_face_db, add_person_to_db

# ---------------------------
# CONFIG
# ---------------------------
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Global DB vars
_db = None
_db_masked = {}
_db_unmasked = {}


# ---------------------------
# LAZY LOAD MODELS
# ---------------------------
def load_models():
    from src.detectors.yolo_detector import detect_face
    from src.embeddings.facenet_embedder import get_embedding
    from src.features.lbp import extract_upper_face, lbp_features
    from src.features.fusion import fuse
    from src.recognition.recognize import load_db, identify, cosine

    return detect_face, get_embedding, extract_upper_face, lbp_features, fuse, load_db, identify, cosine


# ---------------------------
# MASK DETECTION
# ---------------------------
def detect_mask(face_rgb):
    h = face_rgb.shape[0]
    lower = face_rgb[h//2:, :, :]
    hsv = cv2.cvtColor(lower, cv2.COLOR_RGB2HSV)

    h_chan = hsv[:, :, 0]
    s_chan = hsv[:, :, 1]
    v_chan = hsv[:, :, 2]

    skin = ((h_chan <= 50) & (s_chan >= 30) & (v_chan >= 50))

    skin_ratio = skin.mean()

    return skin_ratio < 0.25  # masked if low skin detected


# ---------------------------
# MAIN API
# ---------------------------
@app.route("/recognize", methods=["POST"])
def recognize():
    global _db, _db_masked, _db_unmasked
    start_time = time.time()

    # Check image
    if "image" not in request.files:
        return jsonify({"success": False, "error": "Image is required"}), 400

    file = request.files["image"]
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # Load ML components
    detect_face, get_embedding, extract_upper_face, lbp_features, fuse, load_db, identify, cosine = load_models()

    # Load DB once
    if _db is None:
        _db = load_db("data/face_db.pkl")

        # Separate masked/unmasked
        for person, items in _db.items():
            masked_list = []
            unmasked_list = []

            for it in items:
                file_path = it.get("file") if isinstance(it, dict) else ""

                if "mask" in str(file_path).lower():
                    masked_list.append(it)
                else:
                    unmasked_list.append(it)

            if masked_list:
                _db_masked[person] = masked_list

            if unmasked_list:
                _db_unmasked[person] = unmasked_list

    # Load and preprocess image
    img = cv2.imread(filepath)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    face = detect_face(img)
    if face is None:
        return jsonify({"success": False, "error": "No face detected"})

    # Embeddings
    emb = get_embedding(face)
    lbp = lbp_features(extract_upper_face(face))
    fused = fuse(emb, lbp)

    # Overall recognition
    name, score = identify(fused, _db)

    # Mask detection
    masked = detect_mask(face)

    # Masked recognition
    name_masked = None
    score_masked = 0.0
    if _db_masked:
        name_masked, score_masked = identify(fused, _db_masked)

    # Unmasked recognition
    name_unmasked = None
    score_unmasked = 0.0
    if _db_unmasked:
        name_unmasked, score_unmasked = identify(fused, _db_unmasked)

    # TOP 5 MATCHES
    top_matches = []
    for person, items in _db.items():
        person_scores = []
        for it in items:
            vec = it.get("vec") if isinstance(it, dict) else it
            try:
                person_scores.append(cosine(fused, vec))
            except:
                continue

        if person_scores:
            avg = sum(person_scores) / len(person_scores)
            top_matches.append({"person": person, "score": avg})

    top_matches = sorted(top_matches, key=lambda x: x["score"], reverse=True)[:5]
    
    inference_time = time.time() - start_time

    # RESPONSE
    return jsonify({
        "success": True,
        "inference_time": inference_time,
        "masked": bool(masked),

        "name": name,
        "score": float(score),

        "name_masked": name_masked,
        "score_masked": float(score_masked),

        "name_unmasked": name_unmasked,
        "score_unmasked": float(score_unmasked),

        "top_matches": top_matches
    })


@app.route("/add-person", methods=["POST"])
def add_person():
    """Add a new person to the face database with multiple images.
    
    Accepts:
    - Form field 'name': person's name (string)
    - File field 'images': one or more image files (backward compat: 'image' field for single file)
    
    Process:
    1. Load existing face_db.pkl
    2. For each uploaded image:
       - Detect face using YOLO
       - Extract and compute FaceNet embedding
       - Compute fused features (embedding + LBP)
       - Add to database
    3. Save updated face_db.pkl
    4. Update in-memory _db cache
    
    Returns:
    {
        "status": "ok",
        "name": person_name,
        "added": count_of_embeddings_added,
        "files": [list of saved file paths]
    }
    """
    global _db

    # Validate input
    name = request.form.get("name", "").strip()
    if not name:
        return jsonify({"error": "name is required", "status": "fail"}), 400

    # Accept both 'images' (multiple) and 'image' (single) for backward compatibility
    images = request.files.getlist("images")
    if not images and "image" in request.files:
        images = [request.files.get("image")]

    if not images:
        return jsonify({"error": "image(s) required", "status": "fail"}), 400

    # Load ML components
    detect_face, get_embedding, extract_upper_face, lbp_features, fuse, load_db, identify, cosine = load_models()

    # Load existing database using new module
    db_path = os.path.join(os.getcwd(), "data", "face_db.pkl")
    db = load_face_db(db_path)

    saved_files = []
    embeddings = []
    
    for file in images:
        if not file or file.filename == "":
            continue
            
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        try:
            file.save(filepath)

            # Load image and detect face
            img = cv2.imread(filepath)
            if img is None:
                print(f"Failed to read image: {filepath}")
                continue
                
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            face = detect_face(img)
            if face is None:
                print(f"No face detected in: {filepath}")
                continue

            # Compute FaceNet embedding
            emb = get_embedding(face)
            
            # Compute LBP features and fuse
            lbp = lbp_features(extract_upper_face(face))
            fused = fuse(emb, lbp)

            embeddings.append(fused)
            saved_files.append(filepath)
            
        except Exception as e:
            print(f"Error processing image {filename}: {e}")
            continue

    if not embeddings:
        return jsonify({"error": "no faces detected in provided images", "status": "fail"}), 400

    # Add embeddings to database using new module
    num_added = add_person_to_db(db, name, embeddings, saved_files)

    # Save updated database
    if not save_face_db(db, db_path):
        return jsonify({"error": "failed to persist database", "status": "fail"}), 500

    # Update in-memory cache
    if _db is not None:
        if name not in _db:
            _db[name] = []
        _db[name].extend(db.get(name, [])[-num_added:])

    return jsonify({
        "status": "ok",
        "name": name,
        "added": num_added,
        "files": saved_files
    }), 200


# ---------------------------
# RUN SERVER
# ---------------------------
if __name__ == "__main__":
    # Bind to 0.0.0.0 so the app is reachable from other devices on the LAN
    app.run(host="0.0.0.0", port=5000, debug=True)
