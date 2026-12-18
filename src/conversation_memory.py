from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class ConversationTurn:
    question: str
    answer: str


class ConversationMemory:
    def __init__(self, max_turns: int = 6) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1.")

        self._turns: deque[ConversationTurn] = deque(maxlen=max_turns)

    @property
    def turns(self) -> tuple[ConversationTurn, ...]:
        return tuple(self._turns)

    def add_turn(self, question: str, answer: str) -> None:
        question = question.strip()
        answer = answer.strip()
        if not question or not answer:
            raise ValueError("Conversation turns require a question and an answer.")

        self._turns.append(ConversationTurn(question=question, answer=answer))

    def build_contextual_query(self, question: str) -> str:
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be blank.")
        if not self._turns:
            return question

        history = [
            line
            for turn in self._turns
            for line in (f"User: {turn.question}", f"Assistant: {turn.answer}")
        ]
        return "\n".join(
            ["Conversation history:", *history, f"Current question: {question}"]
        )
