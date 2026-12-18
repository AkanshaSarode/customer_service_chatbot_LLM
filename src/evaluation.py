from .embedding import search_faqs


EVALUATION_CASES: tuple[tuple[str, str | None], ...] = (
    (
        "I have never done programming in my life. Can I take this course?",
        "I have never done programming in my life. Can I take this course?",
    ),
    (
        "Should I learn Power BI or Tableau?",
        "Power BI or Tableau which one is better?",
    ),
    (
        "What are the bootcamp prerequisites?",
        "Is there any prerequisite for taking this bootcamp ?",
    ),
    ("Do you offer a JavaScript course?", None),
    ("What is your return policy?", "100% refund"),
)


def evaluate_retrieval(k: int = 4) -> tuple[int, int]:
    if k < 1:
        raise ValueError("k must be at least 1.")

    passed = 0
    for question, expected_content in EVALUATION_CASES:
        documents = search_faqs(question, k=k)
        if expected_content is None:
            case_passed = not documents
        else:
            case_passed = any(
                expected_content.casefold() in document.page_content.casefold()
                for document in documents
            )

        status = "PASS" if case_passed else "FAIL"
        print(f"{status}: {question}")
        if not case_passed and documents:
            print(f"  Retrieved: {documents[0].page_content.splitlines()[0]}")
        passed += case_passed

    return passed, len(EVALUATION_CASES)


def main() -> int:
    passed, total = evaluate_retrieval()
    print(f"Retrieval evaluation: {passed}/{total} cases passed.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
