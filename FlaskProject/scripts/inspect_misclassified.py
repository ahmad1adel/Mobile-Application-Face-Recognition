import os
import sys
import csv
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

def iter_images_from_csv(csv_path):
    base = os.path.dirname(csv_path)
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        rdr = csv.reader(f)
        for row in rdr:
            if not row or len(row) < 2:
                continue
            img, label = row[0].strip(), row[1].strip()
            if img and img[0] == '\ufeff':
                img = img.lstrip('\ufeff')
            img = img.strip(' "\'')
            imgp = img if os.path.isabs(img) else os.path.normpath(os.path.join(base, img))
            yield imgp, label


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True)
    p.add_argument('--db', default='data/face_db.pkl')
    p.add_argument('--out', default='test/misclassified')
    p.add_argument('--max', type=int, default=200)
    args = p.parse_args()

    try:
        from app import _ensure_models
    except Exception as e:
        print('Failed to import _ensure_models from app:', e)
        sys.exit(1)

    res = _ensure_models()
    if isinstance(res, (list, tuple)) and len(res) >= 7:
        detect_face, get_embedding, extract_upper_face, lbp_features, fuse, load_db, identify = res[:7]
    else:
        raise RuntimeError('Unexpected _ensure_models() return value')

    db = load_db(args.db)

    os.makedirs(args.out, exist_ok=True)
    out_csv = os.path.join(args.out, 'misclassified.csv')

    import cv2

    rows = []
    count = 0
    for imgp, label in iter_images_from_csv(args.csv):
        if args.max and count >= args.max:
            break
        if not os.path.isfile(imgp):
            continue
        img = cv2.imread(imgp)
        if img is None:
            continue
        count += 1
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        face = detect_face(rgb)
        if face is None:
            pred = '__UNKNOWN__'
            score = 0.0
            top_sample = ''
        else:
            emb = get_embedding(face)
            lbp = lbp_features(extract_upper_face(face))
            fused = fuse(emb, lbp)
            pred, score = identify(fused, db)
            top_sample = ''
            try:
                cand = db.get(pred)
                if cand and isinstance(cand, list) and len(cand) > 0 and isinstance(cand[0], dict):
                    top_sample = cand[0].get('file','')
            except Exception:
                pass

        if pred != label:
            safe_name = os.path.splitext(os.path.basename(imgp))[0]
            out_full = os.path.join(args.out, f"{safe_name}__{label}__pred={pred}.jpg")
            cv2.imwrite(out_full, img)
            if face is not None:
                face_bgr = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
                out_face = os.path.join(args.out, f"{safe_name}__face__{label}__pred={pred}.jpg")
                cv2.imwrite(out_face, face_bgr)

            rows.append((imgp, label, pred, f"{score:.4f}", top_sample))

    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['image', 'label', 'pred', 'score', 'top_sample'])
        w.writerows(rows)

    print(f"Scanned {count} images, misclassified: {len(rows)}. Saved outputs to {args.out}")


if __name__ == '__main__':
    main()
