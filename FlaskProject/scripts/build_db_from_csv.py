import os
import csv
import pickle
import argparse

def read_csv_pairs(csv_path):
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        rdr = csv.reader(f)
        for row in rdr:
            if not row or len(row) < 2:
                continue
            img, label = row[0].strip(), row[1].strip()
            if img and img[0] == '\ufeff':
                img = img.lstrip('\ufeff')
            yield img, label

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True, help='CSV file with image_path,person')
    p.add_argument('--out', default='data/face_db.pkl', help='Output pickle path')
    args = p.parse_args()

    # lazy import heavy modules
    try:
        from src.detectors.yolo_detector import detect_face
        from src.embeddings.facenet_embedder import get_embedding
        from src.features.lbp import extract_upper_face, lbp_features
        from src.features.fusion import fuse
    except Exception as e:
        print('Failed importing model functions:', e)
        raise

    import cv2
    db = {}
    total = 0
    skipped = 0
    for imgp, label in read_csv_pairs(args.csv):
        total += 1
        if not os.path.isabs(imgp):
            imgp = os.path.normpath(os.path.join(os.path.dirname(args.csv), imgp))
        img = cv2.imread(imgp)
        if img is None:
            print('WARN: cannot read', imgp)
            skipped += 1
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        face = detect_face(img)
        if face is None:
            print('WARN: no face detected for', imgp)
            skipped += 1
            continue
        emb = get_embedding(face)
        ub = extract_upper_face(face)
        lbp = lbp_features(ub)
        fused = fuse(emb, lbp)
        db.setdefault(label, []).append({'vec': fused, 'file': imgp})

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump(db, f)

    print(f'Processed {total} images, skipped {skipped}, saved DB to {args.out}')

if __name__ == '__main__':
    main()
