
# Use HuggingFace sentence-transformers for local embedding
from sentence_transformers import SentenceTransformer
import numpy as np

# Load the model once (small, fast model)
_MODEL = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def get_embedding(text):
    """
    Get embedding for a text using a local HuggingFace model.
    Returns a list of floats (embedding vector).
    """
    emb = _MODEL.encode([text], show_progress_bar=False, normalize_embeddings=True)
    return emb[0].tolist()
