
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from config import (
    GROQ_API_KEY,
    LLM_MODEL,
    LLM_TEMPERATURE
)


llm = ChatGroq(
    model=LLM_MODEL,
    temperature=LLM_TEMPERATURE,
    api_key=GROQ_API_KEY
)


prompt = ChatPromptTemplate.from_template(
    """
You are a helpful RAG assistant.

Answer the user's question using ONLY the provided context.

If the answer cannot be found in the context,
say that you do not have enough information.

Do not make up information.

Context:

{context}

Question:

{question}

Answer:
"""
)

def format_documents(documents):

    formatted_documents = []

    for i, doc in enumerate(documents, start=1):

        formatted_documents.append(
            f"""
Document {i}

Content:
{doc.page_content}

Metadata:
{doc.metadata}
"""
        )

    return "\n\n".join(formatted_documents)


def hybrid_rag(question, hybrid_retriever):

    documents = hybrid_retriever.invoke(question)

    context = format_documents(documents)

    messages = prompt.invoke(
        {
            "context": context,
            "question": question
        }
    )

    # Generate answer
    response = llm.invoke(messages)

    return response.content, documents
