import asyncio
from typing import cast

from config import settings
from errors import LLMError
from providers import AsyncLLMManager
from schemas import ChatMessage, ChatRequest, Effort, LLMProvider

COMPANIES: dict[str, LLMProvider] = {"OpenAI": "openai", "Anthropic": "anthropic"}
MODELS: dict[LLMProvider, list[str]] = {
    "openai": ["gpt-5.5", "gpt-5.4"],
    "anthropic": ["claude-haiku-5-5"],
}
DEFAULT_MODELS: dict[LLMProvider, str] = {
    "openai": "gpt-5.4",
    "anthropic": "claude-haiku-5-5",
}
EFFORTS = ["low", "medium", "high"]
DEFAULT_EFFORT: Effort = "medium"
MAX_TOKENS = 4096


def choose(title: str, options: list[str], default: str | None = None) -> str:
    print(f"\n{title}")
    for number, option in enumerate(options, start=1):
        print(f"  {number}. {option}")
    if default is not None:
        print("Press Enter to use the default.")

    while True:
        answer = input("Choose a number: ").strip()
        if not answer and default is not None:
            return default
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        print("Invalid option, try again")


async def main() -> None:
    default_option = f"Default ({settings.llm_provider})"
    company = choose(
        "Choose a company:", [*COMPANIES, default_option], default=default_option
    )

    if company == default_option:
        manager = AsyncLLMManager()
        model = DEFAULT_MODELS[manager.provider]
        effort = DEFAULT_EFFORT
    else:
        manager = AsyncLLMManager(COMPANIES[company])
        model = choose("Choose a model:", MODELS[manager.provider])
        effort = cast(Effort, choose("Choose an effort level:", EFFORTS))

    messages: list[ChatMessage] = []

    print(
        f"\nUsing {manager.provider} {model} with {effort} effort. Type 'exit' to quit."
    )

    while True:
        prompt = input("\nYou: ").strip()
        if prompt.lower() == "exit":
            break
        if not prompt:
            continue

        messages.append(ChatMessage(role="user", content=prompt))
        request = ChatRequest(
            messages=messages, model=model, max_tokens=MAX_TOKENS, effort=effort
        )

        print("\nAssistant: ", end="", flush=True)
        answer = ""
        try:
            async for text in manager.generate(request):
                print(text, end="", flush=True)
                answer += text
            print()
        except LLMError as error:
            print(f"\nError: {error}")
            messages.pop()
            continue

        if answer.strip():
            messages.append(ChatMessage(role="assistant", content=answer))
        else:
            print("The model returned no text. Try again.")
            messages.pop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")
