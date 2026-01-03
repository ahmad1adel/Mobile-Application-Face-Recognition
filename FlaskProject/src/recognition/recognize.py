import numpy as np
from numpy.linalg import norm
import pickle
from typing import Dict, List, Tuple, Any


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (norm(a) * norm(b) + 1e-10))


def load_db(path: str = 'data/face_db.pkl') -> Dict[str, List[dict]]:
    """Load DB where each person maps to a list of {'vec': np.ndarray, 'file': path} entries.

    This will convert any raw lists of arrays into the structured form.
    """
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
                vec = it
                file = None
            out.append({'vec': np.asarray(vec, dtype=np.float32), 'file': file})
        db[person] = out
    return db


def compare_embeddings(probe_embedding: np.ndarray, stored_embeddings: List[np.ndarray], threshold: float = 0.6) -> Tuple[bool, float]:
    """Compare a probe embedding against a list of stored embeddings using cosine similarity.
    
    Args:
        probe_embedding: The query embedding vector (e.g., shape (512,) for FaceNet)
        stored_embeddings: List of stored embedding vectors for a person
        threshold: Similarity threshold for a match (0 to 1)
    
    Returns:
        (is_match: bool, avg_score: float) where is_match is True if avg_score >= threshold
    """
    probe = np.asarray(probe_embedding, dtype=np.float32)
    
    if not stored_embeddings:
        return False, 0.0
    
    sims = []
    for stored in stored_embeddings:
        stored_vec = np.asarray(stored, dtype=np.float32)
        sims.append(cosine(probe, stored_vec))
    
    avg_score = float(sum(sims) / len(sims))
    is_match = avg_score >= threshold
    
    return is_match, avg_score


def identify(fused_vector: np.ndarray, db: Dict[str, List[dict]], threshold: float = 0.8, top_k: int = 5) -> Tuple[Any, float]:
    """Identify person by computing cosine similarity to stored vectors.

    For each person, compute similarities to their stored vectors, take the top_k
    highest similarities, average them to get the person's score. Return best
    person and score, or (None, score) if below threshold.
    """
    fv = np.asarray(fused_vector, dtype=np.float32)
    best_person = None
    best_score = -1.0

    for person, items in db.items():
        sims = []
        for it in items:
            v = np.asarray(it['vec'], dtype=np.float32)
            sims.append(cosine(fv, v))
        if not sims:
            continue
        sims_sorted = sorted(sims, reverse=True)
        top = sims_sorted[:top_k]
        avg = float(sum(top) / len(top))
        if avg > best_score:
            best_score = avg
            best_person = person

    if best_score < threshold:
        return None, best_score

    return best_person, best_score
