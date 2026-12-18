import re
from functools import lru_cache
from pathlib import Path

import faiss
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_community.vectorstores import FAISS
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_huggingface import HuggingFaceEmbeddings


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_DIR / "dataset" / "dataset.csv"
VECTORDB_PATH = PROJECT_DIR / "faiss_index_hf"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RELEVANCE_SCORE_THRESHOLD = 0.5
LEXICAL_MATCH_THRESHOLD = 0.75

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "can", "do", "does", "for", "how", "i",
        "in", "is", "it", "me", "my", "of", "on", "or", "the", "this",
        "to", "what", "when", "where", "which", "who", "why", "with",
        "you", "your",
    }
)
_TERM_EQUIVALENTS = {
    "return": frozenset({"return", "refund", "refunded", "refundable"}),
    "refund": frozenset({"return", "refund", "refunded", "refundable"}),
}


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_faq_documents() -> list[Document]:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    loader = CSVLoader(
        file_path=str(DATASET_PATH),
        source_column="prompt",
        encoding="cp1252",
    )
    return loader.load()


def create_faiss_index() -> int:
    documents = load_faq_documents()
    vector_store = FAISS.from_documents(documents, get_embeddings())
    vector_store.save_local(str(VECTORDB_PATH))
    load_faiss_index.cache_clear()
    return len(documents)


@lru_cache(maxsize=1)
def load_faiss_index() -> FAISS:
    if not VECTORDB_PATH.exists():
        raise FileNotFoundError(
            "Hugging Face knowledge base not found. Click 'Create Knowledgebase' first."
        )

    return FAISS.load_local(
        str(VECTORDB_PATH),
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )


def _has_strong_keyword_match(question: str, content: str) -> bool:
    query_terms = {
        token
        for token in _TOKEN_PATTERN.findall(question.casefold())
        if token not in _STOP_WORDS
    }
    if len(query_terms) < 2:
        return False

    content_terms = set(_TOKEN_PATTERN.findall(content.casefold()))
    matched_terms = sum(
        bool(_TERM_EQUIVALENTS.get(term, {term}) & content_terms)
        for term in query_terms
    )
    return matched_terms / len(query_terms) >= LEXICAL_MATCH_THRESHOLD


def _cosine_similarity_from_squared_l2(squared_l2_distance: float) -> float:
    return 1.0 - squared_l2_distance / 2.0


def search_faqs(question: str, *, k: int = 4) -> list[Document]:
    question = question.strip()
    if not question:
        raise ValueError("Question cannot be blank.")
    if k < 1:
        raise ValueError("k must be at least 1.")

    vector_store = load_faiss_index()
    if vector_store.index.metric_type != faiss.METRIC_L2:
        raise RuntimeError("FAQ index must use squared Euclidean distance.")

    matches = vector_store.similarity_search_with_score(question, k=k)
    return [
        document
        for document, squared_l2_distance in matches
        if (
            _cosine_similarity_from_squared_l2(float(squared_l2_distance))
            >= RELEVANCE_SCORE_THRESHOLD
            or _has_strong_keyword_match(question, document.page_content)
        )
    ]


class FAQRetriever(BaseRetriever):
    k: int = 4

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        return search_faqs(query, k=self.k)
