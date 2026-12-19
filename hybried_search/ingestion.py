
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from config import (
    PDF_PATH,
    EMBEDDING_MODEL,
    COLLECTION_NAME,
    PERSIST_DIRECTORY
)

def load_and_split_documents():

    loader = PyPDFLoader(PDF_PATH)

    documents = loader.load()

    print(f"Loaded documents: {len(documents)}")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Total chunks: {len(chunks)}")

    return chunks

def create_vector_database(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIRECTORY
    )
    print("Chroma vector database created.")
    return vectorstore

if __name__ == "__main__":

    chunks = load_and_split_documents()

    create_vector_database(chunks)
