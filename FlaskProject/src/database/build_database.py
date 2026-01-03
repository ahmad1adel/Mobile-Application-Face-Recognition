import os, pickle
from src.detectors.yolo_detector import detect_face
from src.embeddings.facenet_embedder import get_embedding
from src.features.lbp import extract_upper_face, lbp_features
from src.features.fusion import fuse

# dataset root: try common locations (project `data/` or the provided `Proposed dataset/`)
POSSIBLE_ROOTS = [
    os.path.join(os.getcwd(), 'data'),
    os.path.join(os.getcwd(), 'Proposed dataset'),
    os.path.join(os.path.dirname(__file__), '..', '..', 'Proposed dataset'),
    os.path.join(os.path.dirname(__file__), '..', '..', 'data'),
]

DATA_ROOT = None
for root in POSSIBLE_ROOTS:
    # normalize path
    root = os.path.normpath(root)
    target = os.path.join(root, 'Dataset-With mask')
    if os.path.isdir(target):
        DATA_ROOT = root
        break

if DATA_ROOT is None:
    raise FileNotFoundError(
        "Can't find dataset folder. Expected 'Dataset-With mask' under one of: "
        + ", ".join([os.path.normpath(p) for p in POSSIBLE_ROOTS])
    )

# output DB placed next to DATA_ROOT (fallback to project root/data)
OUT_DB = os.path.join(os.path.dirname(DATA_ROOT), 'face_db.pkl')

face_db = {}  # {person_name: [np arrays]}

dataset_mask_dir = os.path.join(DATA_ROOT, 'Dataset-With mask')
persons = sorted([
    d for d in os.listdir(dataset_mask_dir)
    if os.path.isdir(os.path.join(dataset_mask_dir, d))
])

for person in persons:
    vectors=[]
    # masked folder
    mask_folder = os.path.join(DATA_ROOT, 'Dataset-With mask', person)
    if not os.path.isdir(mask_folder):
        # skip if expected masked folder doesn't exist for this person
        continue
    for f in os.listdir(mask_folder):
        p = os.path.join(mask_folder, f)
        # read opencv BGR then convert to RGB
        import cv2
        img = cv2.imread(p)
        if img is None: continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        face = detect_face(img)
        if face is None: continue
        emb = get_embedding(face)
        lbp = lbp_features(extract_upper_face(face))
        fused = fuse(emb, lbp)
        vectors.append(fused)
    # unmasked folder (similar)
    # ...
    face_db[person] = vectors

with open(OUT_DB, 'wb') as f:
    pickle.dump(face_db, f)
