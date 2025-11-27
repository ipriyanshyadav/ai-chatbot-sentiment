from typing import Tuple


def generate_reply(user_message: str, sentiment: str) -> str:
    text = user_message.lower().strip()
    if any(greet in text for greet in ["hi", "hello", "hey"]):
        base_reply = "Hello! How can I help you today?"
    elif "help" in text or "issue" in text or "problem" in text:
        base_reply = "I understand you're facing an issue. Tell me more, I’ll try to assist."
    elif "thank" in text:
        base_reply = "You're welcome! Happy to help."
    elif "your name" in text:
        base_reply = "I'm a sentiment-aware AI assistant built with FastAPI and PyTorch."
    else:
        base_reply = "Got it. Let me think about that for a moment."


    if sentiment == "negative":
        prefix = "I'm really sorry you're feeling this way. "
    elif sentiment == "positive":
        prefix = "That's great to hear! "
    elif sentiment == "neutral":
        prefix = ""
    else:
        prefix = ""

    return prefix + base_reply


def debug_reply(user_message: str, sentiment: str, score: float) -> Tuple[str, str]:
    reply = generate_reply(user_message, sentiment)
    debug_info = f"[DEBUG] Detected sentiment={sentiment}, confidence={score:.2f}"
    return reply, debug_info
