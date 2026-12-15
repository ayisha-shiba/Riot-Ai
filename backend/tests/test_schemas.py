import pytest
from pydantic import ValidationError

from app.schemas.chat import ChatRequest, RIOTStructuredResponse


def test_valid_chat_request():
    request = ChatRequest(message="Explain Python")
    assert request.message == "Explain Python"


def test_empty_message_rejected():
    with pytest.raises(ValidationError):
        ChatRequest(message="")


def test_valid_structured_response():
    response = RIOTStructuredResponse(
        answer="Python is a programming language",
        summary="Python is beginner friendly",
        suggestions=["Learn variables"],
    )

    assert isinstance(response.suggestions, list)


def test_missing_structured_field_rejected():
    with pytest.raises(ValidationError):
        RIOTStructuredResponse(
            answer="Python is a language",
            summary="Python is beginner friendly",
        )