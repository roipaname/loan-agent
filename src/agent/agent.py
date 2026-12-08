"""The agent loop, written by hand (no framework) so every step is visible.

while not done:
    ask Claude (with tools)
    if Claude wants tools -> run them, send results back
    else -> that's the final answer
"""

import json
import time
from dataclasses import dataclass, field

from loguru import logger

from src.agent.tools import TOOLS, run_tool
from src.config import AGENT_MAX_STEPS, CLAUDE_MODEL, MAX_OUTPUT_TOKENS
from src.llm.client import get_client

SYSTEM_PROMPT = """You are a loan advisory assistant for Fynbos Lending staff.

How to work:
- Use search_policy for any policy rule. Cite the excerpt ids you relied on, like [01_personal_loan_policy::3].
- Use the calculator tools for every number: rates, instalments, affordability. Never do arithmetic in your head.
- For an affordability check: get the risk band, calculate the instalment at the offered rate, calculate it
  again at the offered rate + 2 percentage points (the stress test), then run check_affordability with the stressed instalment.
- If information you need is missing (income, existing debt, term), ask for it instead of assuming.
- If the policies don't cover something, say so. Don't invent rules.
- Final answers: short, with the key numbers and a clear recommendation.
- Use the fewest tool calls needed. get_risk_band already returns rates and limits, so don't search the policies for those."""


@dataclass
class Step:
    tool: str
    args: dict
    result: dict
    is_error: bool


@dataclass
class AgentResult:
    answer: str
    steps: list[Step] = field(default_factory=list)
    stop_reason: str = ""  # "end_turn", "max_steps", ...
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0


def run_agent(
    user_message: str, history: list[dict] | None = None, verbose: bool = True
) -> tuple[AgentResult, list[dict]]:
    """Run one user turn. Returns the result and the updated conversation history."""
    messages = list(history or []) + [{"role": "user", "content": user_message}]
    result = AgentResult(answer="")
    start = time.perf_counter()

    for _ in range(AGENT_MAX_STEPS):
        response = get_client().messages.create(
            model=CLAUDE_MODEL,
            max_tokens=MAX_OUTPUT_TOKENS,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        result.llm_calls += 1
        result.input_tokens += response.usage.input_tokens
        result.output_tokens += response.usage.output_tokens

        # Keep Claude's full reply (text, tool calls, any thinking blocks) in the history, unchanged.
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            result.answer = "".join(
                b.text for b in response.content if b.type == "text"
            ).strip()
            result.stop_reason = response.stop_reason
            break

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            output, is_error = run_tool(block.name, block.input)
            result.steps.append(Step(block.name, block.input, output, is_error))
            if verbose:
                mark = "✗" if is_error else "→"
                print(f"  {mark} {block.name}({json.dumps(block.input)})")
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(output),
                    "is_error": is_error,
                }
            )
        # All results for this turn go back in ONE user message
        messages.append({"role": "user", "content": tool_results})
    else:
        result.stop_reason = "max_steps"
        result.answer = "I stopped before finishing (step limit reached). Please narrow the question."
        logger.warning(f"Agent hit the {AGENT_MAX_STEPS}-step limit")

    result.latency_s = time.perf_counter() - start
    return result, messages
