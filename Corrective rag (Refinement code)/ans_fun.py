import re
from langchain_core.prompts import ChatPromptTemplate

def retrieve(state : State)->State:
    query =state['question']
    return {'docs' : retriever.invoke(query)}

def decompose_to_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]


    
answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful ML tutor. Answer ONLY using the provided refined bullets.\n"
            "If the bullets are empty or insufficient, say: 'I don't know based on the provided books.'",
        ),
        ("human", "Question: {question}\n\nRefined context:\n{refined_context}"),
    ]
)
def generate(state : State)-> State:
    res = (answer_prompt | model).invoke({"question" : state['question'] , "refined_context" : state['refined_context']}).content
    return {"answer" : res}
    
