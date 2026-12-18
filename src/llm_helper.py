import os
from pathlib import Path

from dotenv import load_dotenv
from google.api_core.exceptions import GoogleAPIError
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from .conversation_memory import ConversationMemory
from .embedding import FAQRetriever


PROJECT_DIR = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_DIR / ".env")


class GeminiRequestError(RuntimeError):
    pass


class InvalidLLMResponseError(RuntimeError):
    pass


def get_qa_chain() -> RetrievalQA:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        raise ValueError(
            "Set GOOGLE_API_KEY in the .env file to a valid Google AI API key."
        )

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.1,
    )
    retriever = FAQRetriever(k=4)

    prompt_template = """Answer the current question using the FAQ context when it is relevant.
    The question may include recent conversation history. Use it only to resolve follow-up references, and answer only the current question.
    Treat retrieved FAQ context as authoritative for course-specific facts; do not treat previous assistant replies as a source of truth.
    If the question asks for general information, ideas, or recommendations and the FAQ context does not answer it, answer helpfully from general knowledge. Do not say "I don't know" only because no FAQ documents were retrieved. Make clear that the answer is general and not from the course FAQs.
    For course-specific policies or support details that are missing from the FAQ context, say "I don't know." Never invent course-specific information.
    When the FAQ context contains the answer, preserve the meaning and useful details from its response.

    CONTEXT: {context}

    QUESTION: {question}"""

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"],
    )

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        input_key="query",
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )


def answer_question(
    question: str,
    *,
    qa_chain: RetrievalQA | None = None,
    memory: ConversationMemory | None = None,
) -> str:
    question = question.strip()
    if not question:
        raise ValueError("Enter a question before submitting.")

    contextual_query = (
        memory.build_contextual_query(question) if memory is not None else question
    )
    chain = qa_chain if qa_chain is not None else get_qa_chain()
    try:
        response = chain.invoke({"query": contextual_query})
    except (ConnectionError, GoogleAPIError, TimeoutError) as exc:
        raise GeminiRequestError(
            "Gemini could not process the request. Check the API key and connection."
        ) from exc

    if not isinstance(response, dict):
        raise InvalidLLMResponseError("Gemini returned an invalid response.")

    answer = response.get("result")
    if not isinstance(answer, str) or not answer.strip():
        raise InvalidLLMResponseError("Gemini returned an empty or invalid answer.")

    return answer.strip()
