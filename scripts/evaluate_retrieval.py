from app.services.rag_service import rag_service


TEST_CASES = [
    {
        "question": "How can physical activity help reduce diabetes risk?",
        "expected_source": "diabetes_guidelines.txt"
    },
    {
        "question": "What foods are recommended for people managing diabetes?",
        "expected_source": "diabetes_guidelines.txt"
    },
    {
        "question": "How does maintaining a healthy weight help prevent diabetes?",
        "expected_source": "diabetes_guidelines.txt"
    },
    {
        "question": "What is the capital of France?",
        "expected_source": None
    }
]


def evaluate_retrieval():

    rag_service.load_vector_store()

    total_queries = len(TEST_CASES)
    source_hits = 0

    for test_case in TEST_CASES:

        question = test_case["question"]
        expected_source = test_case["expected_source"]

        results = rag_service.retrieve_documents(
            question=question,
            k=3
        )

        retrieved_sources = [
            result["source"] for result in results
        ]

        hit = (
            expected_source in retrieved_sources
            if expected_source
            else len(results) == 0
        )

        if hit:
            source_hits += 1

        print("\nQuestion:", question)
        print("Expected source:", expected_source)
        print("Retrieved sources:", retrieved_sources)
        print("Source hit:", hit)

        for index, result in enumerate(results, start=1):
            print(
                f"Result {index}: "
                f"Distance={result['score']:.4f}, "
                f"Source={result['source']}"
            )

    accuracy = source_hits / total_queries

    print("\nRetrieval Evaluation")
    print("--------------------")
    print("Total queries:", total_queries)
    print("Source hits:", source_hits)
    print("Source hit rate:", round(accuracy * 100, 2), "%")


if __name__ == "__main__":
    evaluate_retrieval()