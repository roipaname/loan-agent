"""Interactive chat with the loan agent. Remembers the conversation until you quit.

uv run python -m src.agent.chat
uv run python -m src.agent.chat "Can a client with score 710 afford R120,000 over 48 months?"
"""

import sys

from src.agent.agent import run_agent


def show(result) -> None:
    print(f"\n{result.answer}\n")
    print(
        f"[{len(result.steps)} tool calls | {result.llm_calls} LLM calls | "
        f"{result.input_tokens} in / {result.output_tokens} out tokens | "
        f"{result.latency_s:.1f}s | stop: {result.stop_reason}]"
    )


def main() -> None:
    if len(sys.argv) > 1:
        result, _ = run_agent(" ".join(sys.argv[1:]))
        show(result)
        return

    print("Fynbos loan agent. Type a question, 'reset' to clear memory, 'q' to quit.")
    history: list[dict] = []
    while True:
        try:
            text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"q", "quit", "exit"}:
            break
        if text.lower() == "reset":
            history = []
            print("(memory cleared)")
            continue
        if text:
            result, history = run_agent(text, history)
            show(result)


if __name__ == "__main__":
    main()
