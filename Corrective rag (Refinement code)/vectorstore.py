from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()
docs = (PyPDFLoader("book1.pdf").load()
        + PyPDFLoader("book2.pdf").load()
        + PyPDFLoader("book3.pdf").load()
        )

len(docs)
splitter = RecursiveCharacterTextSplitter(chunk_size = 1000 , chunk_overlap = 200)
chunk = splitter.split_documents(documents=docs)
len(chunk)
for d in chunk:
    d.page_content = d.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")
embeedings = HuggingFaceEmbeddings(model_name= "sentence-transformers/all-MiniLM-L6-v2")
vector_store = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeedings
)
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
strip_model = ChatGoogleGenerativeAI(model= "gemini-3.1-flash-lite")
model  = ChatGroq(model= "llama-3.3-70b-versatile")
