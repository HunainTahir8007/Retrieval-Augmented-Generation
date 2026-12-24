
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is not set in .env")


PDF_PATH = "data/my_document.pdf"


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


COLLECTION_NAME = "hybrid_search_demo"
PERSIST_DIRECTORY = "./chroma_db"


VECTOR_SEARCH_K = 5
BM25_SEARCH_K = 5

VECTOR_WEIGHT = 0.7
BM25_WEIGHT = 0.3

LLM_MODEL = "openai/gpt-oss-120b"
LLM_TEMPERATURE = 0
