
from app.services.rag_service import rag_service
from app.services.reranker_service import reranker_service


def main():

    rag_service.load_vector_store()
    reranker_service.load_model()

    question = "How can physical activity help reduce diabetes risk?"

    print("\nUser Question:")
    print(question)

    documents = rag_service.retrieve_documents(
        question=question,
        k=3
    )

    print("\nFAISS Retrieval Results")
    print("-----------------------")

    for index, document in enumerate(documents, start=1):

        print(f"\nRank: {index}")
        print("Source:", document["source"])
        print("Distance:", document["score"])
        print("Content:", document["content"])

    reranked_documents = reranker_service.rerank(
        question=question,
        documents=documents,
        top_k=3
    )

    print("\nCross-Encoder Reranking Results")
    print("--------------------------------")

    for index, document in enumerate(
        reranked_documents,
        start=1
    ):

        print(f"\nRank: {index}")
        print("Source:", document["source"])
        print("FAISS Distance:", document["score"])
        print("Reranking Score:", document["rerank_score"])
        print("Content:", document["content"])


if __name__ == "__main__":
    main()
