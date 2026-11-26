from app.services.rag_service import rag_service


def main():

    rag_service.load_vector_store()

    documents = rag_service.vector_store.docstore._dict

    print("Total indexed chunks:", len(documents))

    for index, document in enumerate(documents.values(), start=1):

        print(f"\nChunk {index}")
        print("Source:", document.metadata.get("source"))
        print("Page:", document.metadata.get("page"))
        print("Content:")
        print(document.page_content)


if __name__ == "__main__":
    main()