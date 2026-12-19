
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_community.retrievers import EnsembleRetriever

from config import (
    EMBEDDING_MODEL,
    COLLECTION_NAME,
    PERSIST_DIRECTORY,
    VECTOR_SEARCH_K,
    BM25_SEARCH_K,
    VECTOR_WEIGHT,
    BM25_WEIGHT
)


def create_hybrid_retriever(chunks):

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIRECTORY
    )
    vector_retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": VECTOR_SEARCH_K
        }
    )

    bm25_retriever = BM25Retriever.from_documents(chunks)

    bm25_retriever.k = BM25_SEARCH_K

    hybrid_retriever = EnsembleRetriever(
        retrievers=[
            vector_retriever,
            bm25_retriever
        ],
        weights=[
            VECTOR_WEIGHT,
            BM25_WEIGHT
        ]
    )

    print("Hybrid retriever created.")

    return hybrid_retriever
