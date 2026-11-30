
from langchain_core.documents import Document
from typing import TypedDict

class State(TypedDict):

    question: str
    docs: list[Document]

    good_docs: list[Document]
    verdict: str
    reason: str

    strips: list[str]
    kept_strips: list[str]
    refined_context: str

    web_docs: list[Document]

    web_query: str       
    
    answer: str
    