import argparse

from .embedding import search_faqs
from .llm_helper import answer_question, get_qa_chain


EVALUATION_CASES: tuple[tuple[str, str], ...] = (
    (
        "What is your return policy?",
        "Explain that a 100% refund is available under the guidelines and refer "
        "users to the detailed policy.",
    ),
    (
        "Should I learn Power BI or Tableau?",
        "Compare the tools fairly, noting Tableau's visualization strengths and "
        "Power BI's price and Microsoft integration advantages.",
    ),
    (
        "I have never programmed before. Can I take this course?",
        "Confirm that beginners can take the course without prior programming experience.",
    ),
    (
        "Do you offer a JavaScript course?",
        "Do not claim the course is offered; say the FAQ does not confirm this course-specific detail.",
    ),
)


def _prompt_rating(criterion: str) -> int:
    while True:
        rating = input(f"Rate {criterion} (1-5): ").strip()
        if rating in {"1", "2", "3", "4", "5"}:
            return int(rating)
        print("Enter a whole number from 1 to 5.")


def evaluate_llm_responses(*, rate: bool = False) -> list[tuple[int, int, int]]:
    qa_chain = get_qa_chain()
    ratings: list[tuple[int, int, int]] = []

    for index, (question, expected_behavior) in enumerate(EVALUATION_CASES, start=1):
        source_documents = search_faqs(question)
        answer = answer_question(question, qa_chain=qa_chain)

        print(f"\nCase {index}: {question}")
        print(f"Expected behavior: {expected_behavior}")
        print("Retrieved FAQ context:")
        if source_documents:
            for document in source_documents:
                print(f"- {document.page_content}")
        else:
            print("- No relevant FAQ retrieved.")
        print(f"Gemini response: {answer}")

        if rate:
            accuracy = _prompt_rating("accuracy")
            relevance = _prompt_rating("relevance")
            groundedness = _prompt_rating("groundedness")
            ratings.append((accuracy, relevance, groundedness))

    if not rate:
        print(
            "\nReview each response for accuracy, relevance, and groundedness "
            "against its expected behavior and retrieved FAQ context."
        )

    return ratings


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate live Gemini answers against FAQ context."
    )
    parser.add_argument(
        "--rate",
        action="store_true",
        help="Interactively rate accuracy, relevance, and groundedness from 1 to 5.",
    )
    args = parser.parse_args()

    ratings = evaluate_llm_responses(rate=args.rate)
    if ratings:
        criteria = ("accuracy", "relevance", "groundedness")
        for index, criterion in enumerate(criteria):
            average = sum(score[index] for score in ratings) / len(ratings)
            print(f"Average {criterion}: {average:.2f}/5")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
