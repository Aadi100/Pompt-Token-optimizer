"""Support bot. You are reading a docstring that mentions you are, respond, answer and output words on purpose so the scanner must skip it because docstrings are not prompts sent to a model."""
import anthropic

SYSTEM_PROMPT = """You are a highly experienced and extremely friendly support assistant for Acme.
Please make sure that you always answer politely. It is very important that you never share discount codes.
Today is {today}. Think step by step and explain your reasoning before giving your answer."""

QUERY = "SELECT id, name FROM users WHERE active = 1 AND you are not going to respond to this because it is SQL and the output never matters at all here ok"


def ask(client, question, today):
    return client.messages.create(
        model="claude-opus-5-5",
        max_tokens=1024,
        system=SYSTEM_PROMPT.format(today=today),
        messages=[{"role": "user", "content": f"Customer question: {question}. Please answer in a helpful way."}],
    )
