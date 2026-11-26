
from app.services.rag_service import rag_service


def main():
    rag_service.load_vector_store()

    question = "How can physical activity help reduce diabetes risk?"

    results = rag_service.retrieve_documents(
        question=question,
        k=3
    )

    print("\nQuestion:", question)
    print("\nRetrieved documents:")

    for index, result in enumerate(results, start=1):
        print(f"\nResult {index}")
        print("Source:", result["source"])
        print("Distance:", result["score"])
        print("Content:", result["content"])


if __name__ == "__main__":
    main()
