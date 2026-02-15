from typing import List
from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:
    """
    Generates vector embeddings for text chunks.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_chunks(self, chunks: List[str]) -> List[List[float]]:
        """
        Converts text chunks into embeddings.

        Args:
            chunks (List[str]): List of text chunks

        Returns:
            List[List[float]]: List of vector embeddings
        """
        embeddings = self.model.encode(chunks, convert_to_numpy=True)
        return embeddings.tolist()
