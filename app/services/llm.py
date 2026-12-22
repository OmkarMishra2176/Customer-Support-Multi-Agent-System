
from functools import lru_cache

from langchain_openrouter import ChatOpenRouter
from langchain_core.messages import SystemMessage, HumanMessage

from app.config import settings


@lru_cache(maxsize=1)
def chat_model():
    return ChatOpenRouter(
        model=settings.chat_model,
        api_key=settings.openrouter_api_key,
        temperature=0,
    )


def respond(system: str, question: str) -> str:
    output = chat_model().invoke([
        SystemMessage(content=system),
        HumanMessage(content=question)
    ]).content

    if isinstance(output, str):
        return output

    if isinstance(output, list):
        return " ".join(
            item.get("text", "")
            for item in output
            if isinstance(item, dict)
        ).strip()

    return str(output)
