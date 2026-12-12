from langchain_core.documents import Document
from typing import TypedDict

class State(TypedDict):
    question : str 
    docs : list[Document]
    
    strips : list[str]
    kept_strips : list[str]
    refined_context : str
    
    answer : str
    