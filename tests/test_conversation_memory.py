import unittest

from src.conversation_memory import ConversationMemory
from src.llm_helper import answer_question


class StubQAChain:
    def __init__(self) -> None:
        self.query = ""

    def invoke(self, inputs: dict[str, str]) -> dict[str, str]:
        self.query = inputs["query"]
        return {"result": "A 100% refund is available."}


class ConversationMemoryTests(unittest.TestCase):
    def test_contextual_query_includes_history_and_current_question(self) -> None:
        memory = ConversationMemory()
        memory.add_turn("What is the return policy?", "A 100% refund is available.")

        contextual_query = memory.build_contextual_query("How do I request it?")

        self.assertIn("User: What is the return policy?", contextual_query)
        self.assertIn("Assistant: A 100% refund is available.", contextual_query)
        self.assertTrue(
            contextual_query.endswith("Current question: How do I request it?")
        )

    def test_only_the_most_recent_six_turns_are_retained(self) -> None:
        memory = ConversationMemory(max_turns=6)
        for index in range(7):
            memory.add_turn(f"Question {index}", f"Answer {index}")

        self.assertEqual(len(memory.turns), 6)
        self.assertEqual(memory.turns[0].question, "Question 1")
        self.assertEqual(memory.turns[-1].answer, "Answer 6")

    def test_blank_question_is_rejected(self) -> None:
        memory = ConversationMemory()

        with self.assertRaisesRegex(ValueError, "Question cannot be blank"):
            memory.build_contextual_query("  ")

    def test_answer_question_passes_conversation_context_to_the_chain(self) -> None:
        memory = ConversationMemory()
        memory.add_turn("What is the return policy?", "A 100% refund is available.")
        chain = StubQAChain()

        answer = answer_question("How do I request it?", qa_chain=chain, memory=memory)

        self.assertEqual(answer, "A 100% refund is available.")
        self.assertIsNotNone(chain.query)
        self.assertIn("Assistant: A 100% refund is available.", chain.query)
        self.assertTrue(chain.query.endswith("Current question: How do I request it?"))


if __name__ == "__main__":
    unittest.main()
