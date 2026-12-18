import logging
import sys
import time
from functools import lru_cache
from pathlib import Path

import streamlit as st
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.conversation_memory import ConversationMemory
from src.logging_config import setup_logger
from src.langchain_helper import create_vector_db
from src.llm_helper import (
    GeminiRequestError,
    InvalidLLMResponseError,
    answer_question,
    get_qa_chain,
)

# Streamlit app
logger = setup_logger()
logger.info("Customer Service Chatbot application started")

st.set_page_config(page_title="Customer service chatbot")
st.title(" CUSTOMER SERVICE CHATBOT 🤖")
btn = st.button("Create Knowledgebase")
if btn:
    with st.spinner("Creating knowledge base..."):
        try:
            logger.info("Knowledge base creation started")
            create_vector_db()
            logger.info("Knowledge base created successfully")
            st.success("Knowledge base created.")
        except Exception:
            logger.exception("Knowledge base creation failed")
            st.error("Could not create the knowledge base. Check logs/app.log.")

if "conversation_memory" not in st.session_state:
    st.session_state.conversation_memory = ConversationMemory(max_turns=6)

memory: ConversationMemory = st.session_state.conversation_memory
for turn in memory.turns:
    with st.chat_message("user"):
        st.markdown(turn.question)
    with st.chat_message("assistant"):
        st.markdown(turn.answer)

question = st.chat_input("Ask a question or follow up")
if question is not None:
    question = question.strip()
    if not question:
        st.warning("Enter a question before submitting.")
    else:
        with st.chat_message("user"):
            st.markdown(question)
        try:
            with st.chat_message("assistant"):
                with st.spinner("Generating an answer..."):
                    answer = answer_question(question, memory=memory)
                st.markdown(answer)
            memory.add_turn(question, answer)
            logger.info("Chat response generated successfully")
        except (
            FileNotFoundError,
            GeminiRequestError,
            InvalidLLMResponseError,
            ValueError,
        ) as exc:
            logger.exception("Chat response generation failed")
            with st.chat_message("assistant"):
                st.error(str(exc))

# FastAPI app
app = FastAPI(title="Customer Service Chatbot API", version="1.0.0")
logger: logging.Logger = setup_logger("customer_service_api")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.perf_counter()
    try:
        response = await call_next(request)
        duration = time.perf_counter() - start_time
        logger.info(
            "%s %s | Status: %s | Duration: %.3fs",
            request.method,
            request.url.path,
            response.status_code,
            duration,
        )
        return response
    except Exception:
        logger.exception(
            "API request failed: %s %s",
            request.method,
            request.url.path,
        )
        raise


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    answer: str


class KnowledgeBaseResponse(BaseModel):
    status: str
    documents: int


@lru_cache(maxsize=1)
def _get_qa_chain():
    return get_qa_chain()


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be blank.")

    try:
        answer = answer_question(question, qa_chain=_get_qa_chain())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (GeminiRequestError, InvalidLLMResponseError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ChatResponse(answer=answer)


@app.post("/knowledge-base/rebuild", response_model=KnowledgeBaseResponse)
def rebuild_knowledge_base():
    try:
        document_count = create_vector_db()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    _get_qa_chain.cache_clear()
    return KnowledgeBaseResponse(status="created", documents=document_count)
