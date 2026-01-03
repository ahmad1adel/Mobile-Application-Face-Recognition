import pickle
import os
import numpy as np
from typing import Dict, List


def load_face_db(path: str = 'data/face_db.pkl') -> Dict[str, List[dict]]:
    """Load the face database from disk.
    
    Expected structure:
    {
        "PersonName": [
            {"vec": np.ndarray (512,), "file": "path/to/image.jpg"},
            ...
        ],
        ...
    }
    
    If the file doesn't exist, returns an empty dict.
    """
    if not os.path.exists(path):
        return {}
    
    try:
        with open(path, 'rb') as f:
            raw = pickle.load(f)
        
        db = {}
        for person, items in raw.items():
            out = []
            for it in items:
                if isinstance(it, dict) and 'vec' in it:
                    vec = it['vec']
                    file = it.get('file')
                else:
                    # Backward compatibility: raw embedding
                    vec = it
                    file = None
                out.append({'vec': np.asarray(vec, dtype=np.float32), 'file': file})
            db[person] = out
        return db
    except Exception as e:
        print(f"Error loading face_db from {path}: {e}")
        return {}


def save_face_db(db: Dict[str, List[dict]], path: str = 'data/face_db.pkl') -> bool:
    """Save the face database to disk.
    
    Args:
        db: Dictionary mapping person names to lists of embedding entries
        path: Path where to save the pickle file
    
    Returns:
        True if successful, False otherwise
    """
    try:
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(db, f)
        return True
    except Exception as e:
        print(f"Error saving face_db to {path}: {e}")
        return False


def add_person_to_db(
    db: Dict[str, List[dict]],
    name: str,
    embeddings: List[np.ndarray],
    file_paths: List[str] = None
) -> int:
    """Add a person and their embeddings to the database.
    
    Args:
        db: The face database dictionary
        name: Person's name (will be used as key)
        embeddings: List of embedding vectors (each should be shape (512,) for FaceNet)
        file_paths: Optional list of file paths corresponding to each embedding
    
    Returns:
        Number of embeddings added
    """
    if not embeddings:
        return 0
    
    if file_paths is None:
        file_paths = [None] * len(embeddings)
    
    entries = []
    for emb, fpath in zip(embeddings, file_paths):
        entry = {
            'vec': np.asarray(emb, dtype=np.float32),
            'file': fpath
        }
        entries.append(entry)
    
    if name not in db:
        db[name] = []
    
    db[name].extend(entries)
    return len(entries)
