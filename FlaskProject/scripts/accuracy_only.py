import os
import sys
import argparse
import csv

# ensure project root is importable so "from app import _ensure_models" works
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

try:
    from app import _ensure_models
except Exception as e:
    print("Failed to import app._ensure_models:", e)
    sys.exit(1)

UNKNOWN = "__UNKNOWN__"

def iter_images_from_folder(root):
    for label in sorted(os.listdir(root)):
        labdir = os.path.join(root, label)
        if not os.path.isdir(labdir):
            continue
        for fn in sorted(os.listdir(labdir)):
            if fn.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                yield os.path.join(labdir, fn), label

def iter_images_from_csv(csv_path):
    base = os.path.dirname(csv_path)
    # open with utf-8-sig to remove any BOM at the start of the file
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        rdr = csv.reader(f)
        for row in rdr:
            if not row or len(row) < 2:
                continue
            img, label = row[0].strip(), row[1].strip()
            # strip invisible BOM if present and normalize path
            if img and img[0] == '\ufeff':
                img = img.lstrip('\ufeff')
            img = img.strip(' "\'')
            imgp = img if os.path.isabs(img) else os.path.normpath(os.path.join(base, img))
            yield imgp, label

def main():
    p = argparse.ArgumentParser(description="Compute and print accuracy only.")
    p.add_argument('--dataset', '-d', required=True, help='Folder (subfolders per person) or CSV image,label')
    p.add_argument('--db', default='data/face_db.pkl', help='Path to DB pickle used by identify()')
    p.add_argument('--max', type=int, default=0, help='Max images to evaluate (0 = all)')
    args = p.parse_args()

    try:
        res = _ensure_models()
        # support functions returning extra items (e.g. cosine, np)
        if isinstance(res, (list, tuple)) and len(res) >= 7:
            detect_face, get_embedding, extract_upper_face, lbp_features, fuse, load_db, identify = res[:7]
            # optional extras if provided
            if len(res) >= 9:
                cosine = res[7]
                np_mod = res[8]
        else:
            raise ValueError(f"Unexpected _ensure_models() return: {type(res)} len={len(res) if isinstance(res,(list,tuple)) else 'N/A'}")
    except Exception as e:
        print("Failed importing model code (missing deps?):", e)
        sys.exit(1)

    db = load_db(args.db)

    if os.path.isdir(args.dataset):
        pairs = list(iter_images_from_folder(args.dataset))
    else:
        pairs = list(iter_images_from_csv(args.dataset))

    if args.max > 0:
        pairs = pairs[:args.max]

    if not pairs:
        print("No images found in dataset:", args.dataset)
        sys.exit(1)

    total = 0
    correct = 0
    import cv2
    for imgp, label in pairs:
        img = cv2.imread(imgp)
        if img is None:
            print("WARN: cannot read", imgp)
            continue
        total += 1
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        face = detect_face(img)
        if face is None:
            pred = UNKNOWN
        else:
            emb = get_embedding(face)
            lbp = lbp_features(extract_upper_face(face))
            fused = fuse(emb, lbp)
            pred, _score = identify(fused, db)

        if pred == label:
            correct += 1

    acc = (correct / total) if total > 0 else 0.0
    print(f"Images evaluated: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {acc:.4f} ({acc*100:.2f}%)")

if __name__ == "__main__":
    main()