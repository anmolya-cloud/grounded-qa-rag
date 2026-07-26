from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

def embed_texts(texts: list[str]):
    """Takes a list of strings, returns their embeddigns."""
    return model.encode(texts)


def get_top_k_chunks(question_embedding, chunk_embeddings,chunks: list[str], k: int=3):
    """Returns the top-k most similar chunks to the question, best first."""
    similarities = cosine_similarity(question_embedding, chunk_embeddings)[0]
    top_indices = np.argsort(similarities)[-k:][::-1]
    top_chunks = [chunks[i] for i in top_indices]
    return top_chunks, similarities, top_indices