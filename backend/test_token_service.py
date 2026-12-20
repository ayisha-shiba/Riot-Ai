from app.services.token_service import (
    estimate_tokens,
    build_context_window,
)

history = [
    {"role": "user", "content": "My name is Shiba."},
    {"role": "assistant", "content": "Hello Shiba!"},
    {"role": "user", "content": "I am building an AI assistant."},
    {"role": "assistant", "content": "That sounds good."},
]

print("Estimated tokens:", estimate_tokens("Hello RIOT"))

result = build_context_window(
    history=history,
    current_message="What is my name?",
)

print("Messages retained:", len(result))
print(result)



large_history = [
    {
        "role": "user",
        "content": "Explain Python. " * 3000,
    },
    {
        "role": "assistant",
        "content": "Python is a programming language. " * 3000,
    },
    {
        "role": "user",
        "content": "What is an API?",
    },
    {
        "role": "assistant",
        "content": "An API allows software systems to communicate.",
    },
]

trimmed = build_context_window(
    history=large_history,
    current_message="Explain REST APIs.",
)

print("Original messages:", len(large_history))
print("Retained messages:", len(trimmed))