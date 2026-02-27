import chainlit as cl

from agent import ThoughtfulAgent, MAX_INPUT_LENGTH

agent = ThoughtfulAgent()


@cl.on_chat_start
async def on_chat_start():
    await cl.Message(
        content=(
            "**Welcome to Thoughtful AI Support!**\n\n"
            "I can help you learn about our AI-powered healthcare automation "
            "agents. Try asking me about:\n"
            "- **EVA** — Eligibility Verification\n"
            "- **CAM** — Claims Processing\n"
            "- **PHIL** — Payment Posting\n"
            "- General info about Thoughtful AI's agents and their benefits\n\n"
            "How can I help you today?"
        )
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    query = message.content.strip()

    if not query:
        await cl.Message(
            content="It looks like you sent an empty message. Please type a question and I'll do my best to help!"
        ).send()
        return

    history = _build_history()

    response = agent.get_response(query[:MAX_INPUT_LENGTH], history)

    await cl.Message(content=response).send()


def _build_history() -> list[dict]:
    """Extract conversation history from Chainlit's chat context."""
    try:
        messages = cl.chat_context.to_openai()
        history: list[dict] = []
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", "")
            if role in ("user", "assistant") and content:
                history.append({"role": role, "content": content})
        return history
    except Exception:
        return []
