
from ingestion import load_and_split_documents
from retriever import create_hybrid_retriever
from rag import hybrid_rag

def main():
    print("Initializing Hybrid RAG System...")

    chunks = load_and_split_documents()

    hybrid_retriever = create_hybrid_retriever(chunks)

    print("\nHybrid RAG System is ready!")

    while True:

        question = input(
            "\nAsk a question (or type 'exit'): "
        )

        if question.lower().strip() == "exit":
            print("Exiting Hybrid RAG System...")
            break

        answer, documents = hybrid_rag(
            question,
            hybrid_retriever
        )

      

        print(answer)


        for i, doc in enumerate(documents, start=1):

            print(f"Source {i}")

            print(
                "Page:",
                doc.metadata.get("page", "Unknown")
            )

            print(
                "Content:",
                doc.page_content[:300]
            )
            print("-" * 50)

if __name__ == "__main__":
    main()
