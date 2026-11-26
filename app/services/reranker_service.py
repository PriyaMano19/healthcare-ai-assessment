
from sentence_transformers import CrossEncoder


class RerankerService:
    def __init__(self):
        self.model = None
        self.model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def load_model(self):
        if self.model is not None:
            return

        self.model = CrossEncoder(
            self.model_name,
            max_length=512
        )

    def rerank(self, question: str, documents: list, top_k: int = 3):
        if self.model is None:
            raise RuntimeError("Reranker model has not been loaded.")

        if not documents:
            return []

        pairs = [
            (question, document["content"])
            for document in documents
        ]

        scores = self.model.predict(pairs)

        ranked_documents = []

        for document, score in zip(documents, scores):
            ranked_documents.append({
                **document,
                "rerank_score": float(score)
            })

        ranked_documents.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return ranked_documents[:top_k]


reranker_service = RerankerService()
