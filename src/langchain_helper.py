from .embedding import create_faiss_index
from .llm_helper import answer_question, get_qa_chain


def create_vector_db() -> int:
    return create_faiss_index()


if __name__ == "__main__":
    create_vector_db()
    chain = get_qa_chain()
    print(chain.invoke({"query": "hello?"})["result"])
