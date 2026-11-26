
from app.services.rag_service import rag_service
from scripts.evaluation_dataset import EVALUATION_DATASET


def precision_at_k(retrieved, relevant, k):
    retrieved_k = retrieved[:k]

    if not retrieved_k:
        return 0.0

    relevant_count = sum(
        1 for chunk_id in retrieved_k
        if chunk_id in relevant
    )

    return relevant_count / k


def recall_at_k(retrieved, relevant, k):
    if not relevant:
        return 0.0

    retrieved_k = retrieved[:k]

    relevant_count = sum(
        1 for chunk_id in retrieved_k
        if chunk_id in relevant
    )

    return relevant_count / len(relevant)


def reciprocal_rank(retrieved, relevant):
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1 / rank

    return 0.0


def main():

    rag_service.load_vector_store()

    all_precision = []
    all_recall = []
    all_reciprocal_ranks = []

    for test_case in EVALUATION_DATASET:

        question = test_case["question"]
        relevant_chunks = set(test_case["relevant_chunks"])

        results = rag_service.vector_store.similarity_search_with_score(
            question,
            k=3
        )

        retrieved_chunks = []

        for document, score in results:

            chunk_id = rag_service.vector_store.index_to_docstore_id[
                len(retrieved_chunks)
            ]

            retrieved_document = (
                rag_service.vector_store.docstore._dict[chunk_id]
            )

            matching_chunk = None

            for index, indexed_document in enumerate(
                rag_service.vector_store.docstore._dict.values(),
                start=1
            ):
                if indexed_document is retrieved_document:
                    matching_chunk = index
                    break

            if matching_chunk is not None:
                retrieved_chunks.append(matching_chunk)

        precision = precision_at_k(
            retrieved_chunks,
            relevant_chunks,
            k=3
        )

        recall = recall_at_k(
            retrieved_chunks,
            relevant_chunks,
            k=3
        )

        mrr = reciprocal_rank(
            retrieved_chunks,
            relevant_chunks
        )

        all_precision.append(precision)
        all_recall.append(recall)
        all_reciprocal_ranks.append(mrr)

        print("\nQuestion:", question)
        print("Relevant chunks:", sorted(relevant_chunks))
        print("Retrieved chunks:", retrieved_chunks)
        print("Precision@3:", round(precision, 3))
        print("Recall@3:", round(recall, 3))
        print("Reciprocal rank:", round(mrr, 3))

    count = len(EVALUATION_DATASET)

    print("\nOverall Evaluation")
    print("------------------")
    print("Queries:", count)
    print("Mean Precision@3:", round(sum(all_precision) / count, 3))
    print("Mean Recall@3:", round(sum(all_recall) / count, 3))
    print("MRR:", round(sum(all_reciprocal_ranks) / count, 3))


if __name__ == "__main__":
    main()
