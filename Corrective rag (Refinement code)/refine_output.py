from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

class keepordrop(BaseModel):
    keep :bool
filter_prompt = ChatPromptTemplate.from_messages(
    [
         ("system",
            "You are a strict relevance filter.\n"
            "Return keep=true only if the sentence directly helps answer the question.\n"
            "Use ONLY the sentence. Output JSON only."),
         
         ("human", "Question: {question}\n\nSentence:\n{sentence}")
    ]
)

filter_chain = filter_prompt | strip_model.with_structured_output(keepordrop)
