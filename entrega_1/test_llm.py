import asyncio
import sys

from errors import LLMError
from main import DEFAULT_MODELS, MAX_TOKENS
from providers import AsyncLLMManager
from schemas import ChatMessage, ChatRequest

PROMPT = "Describe Python en una sola oración."


async def run_test() -> int:
    manager = AsyncLLMManager()
    model = DEFAULT_MODELS[manager.provider]
    request = ChatRequest(
        messages=[ChatMessage(role="user", content=PROMPT)],
        model=model,
        max_tokens=MAX_TOKENS,
        effort="low",
    )

    print(f"Provider: {manager.provider} | Model: {model}")
    print(f"Prompt: {PROMPT}\n")

    chunks = 0
    try:
        async for text in manager.generate(request):
            print(text, end="", flush=True)
            chunks += 1
    except LLMError as error:
        print(f"\n\nFAIL: {error} (retryable: {error.retryable})")
        return 1

    if chunks == 0:
        print("FAIL: the model returned no text")
        return 1

    print(f"\n\nPASS: received {chunks} text chunks")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run_test()))
