"""Evaluate the agent on scripted scenarios.

    uv run python -m src.evaluation.run_agent_eval --label baseline
    uv run python -m src.evaluation.run_agent_eval --only s04 s06      # run a few

Per-scenario results → data/eval/results/<timestamp>_<label>.jsonl
One summary row per run → data/eval/results/summary.csv
"""

import argparse
import csv
import json
from datetime import datetime

from loguru import logger
from src.agent.agent import run_agent
from src.config import AGENT_MAX_STEPS, CLAUDE_MODEL, DATA_EVAL_DIR
from src.evaluation.checks import check_answer, check_args, check_tools, mean

SCENARIOS_FILE = DATA_EVAL_DIR / "scenarios.jsonl"
RESULTS_DIR = DATA_EVAL_DIR / "results"


def load_scenarios(only: list[str] | None = None) -> list[dict]:
    rows = [json.loads(l) for l in SCENARIOS_FILE.read_text().splitlines() if l.strip()]
    return [r for r in rows if not only or r["id"] in only]


def evaluate_one(sc: dict) -> dict:
    history, steps = [], []
    llm_calls = in_tok = out_tok = 0
    latency = 0.0
    result = None
    for turn in sc["turns"]:  # multi-turn scenarios test memory
        result, history = run_agent(turn, history, verbose=False)
        steps += result.steps
        llm_calls += result.llm_calls
        in_tok += result.input_tokens
        out_tok += result.output_tokens
        latency += result.latency_s

    called = [s.tool for s in steps]
    tools = check_tools(called, sc["required_tools"], sc["forbidden_tools"])
    args = check_args(steps, sc["arg_checks"])
    answer = check_answer(
        result.answer, sc["answer_must_contain"], sc["answer_must_not_contain"]
    )

    return {
        "id": sc["id"],
        "category": sc["category"],
        "prompt": sc["turns"][-1],
        "answer": result.answer,
        "stop_reason": result.stop_reason,
        "tools_called": called,
        "tool_errors": sum(s.is_error for s in steps),
        "tools_ok": tools["ok"],
        "args_ok": args["ok"],
        "answer_ok": answer["ok"],
        "success": tools["ok"]
        and args["ok"]
        and answer["ok"]
        and result.stop_reason != "max_steps",
        "within_budget": len(steps) <= sc["tool_budget"],
        "tool_calls": len(steps),
        "tool_budget": sc["tool_budget"],
        "llm_calls": llm_calls,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "latency_s": round(latency, 2),
        **{k: v for k, v in {**tools, **args, **answer}.items() if k != "ok"},
    }


def summarise(rows: list[dict], label: str) -> dict:
    ok = [r for r in rows if "error" not in r]
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "label": label,
        "model": CLAUDE_MODEL,
        "max_steps": AGENT_MAX_STEPS,
        "n": len(rows),
        "errors": len(rows) - len(ok),
        "task_success": mean(r["success"] for r in ok),
        "tool_selection": mean(r["tools_ok"] for r in ok),
        "argument_accuracy": mean(r["args_ok"] for r in ok),
        "answer_accuracy": mean(r["answer_ok"] for r in ok),
        "within_tool_budget": mean(r["within_budget"] for r in ok),
        "avg_tool_calls": mean(r["tool_calls"] for r in ok),
        "avg_llm_calls": mean(r["llm_calls"] for r in ok),
        "tool_error_rate": mean(r["tool_errors"] > 0 for r in ok),
        "step_limit_hits": sum(r["stop_reason"] == "max_steps" for r in ok),
        "avg_latency_s": mean(r["latency_s"] for r in ok),
        "total_input_tokens": sum(r["input_tokens"] for r in ok),
        "total_output_tokens": sum(r["output_tokens"] for r in ok),
    }


def print_report(summary: dict, rows: list[dict]) -> None:
    print("\n" + "=" * 64)
    print(
        f" AGENT EVAL: {summary['label']}  ({summary['n']} scenarios, model {summary['model']})"
    )
    print("=" * 64)
    for key in [
        "task_success",
        "tool_selection",
        "argument_accuracy",
        "answer_accuracy",
        "within_tool_budget",
        "avg_tool_calls",
        "avg_llm_calls",
        "tool_error_rate",
        "step_limit_hits",
        "avg_latency_s",
    ]:
        print(f"  {key:<20} {summary[key]}")
    print(
        f"  {'tokens (in / out)':<20} {summary['total_input_tokens']} / {summary['total_output_tokens']}"
    )

    print("\n PER SCENARIO")
    for r in rows:
        if "error" in r:
            print(f"  ✗ [{r['id']}] ERROR: {r['error']}")
            continue
        mark = "✓" if r["success"] else "✗"
        budget = (
            ""
            if r["within_budget"]
            else f"  (over budget: {r['tool_calls']}/{r['tool_budget']} tools)"
        )
        print(
            f"  {mark} [{r['id']}] {r['category']:<20} tools={r['tools_called']}{budget}"
        )
        if not r["success"]:
            for key in [
                "missing_tools",
                "forbidden_used",
                "failed_args",
                "missing_facts",
                "forbidden_facts",
            ]:
                if r.get(key):
                    print(f"        - {key}: {r[key]}")
            print(f"        answer: {r['answer'][:160]}")
    print()


def save(rows: list[dict], summary: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    detail = RESULTS_DIR / f"{stamp}_{summary['label']}.jsonl"
    with detail.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    summary_path = RESULTS_DIR / "summary.csv"
    is_new = not summary_path.exists()
    with summary_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary))
        if is_new:
            writer.writeheader()
        writer.writerow(summary)
    logger.info(f"Saved {detail.name} and appended to {summary_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the loan agent")
    parser.add_argument("--label", default="run")
    parser.add_argument("--only", nargs="*", help="scenario ids to run, e.g. s01 s04")
    args = parser.parse_args()

    scenarios = load_scenarios(args.only)
    rows = []
    for i, sc in enumerate(scenarios, start=1):
        logger.info(f"[{i}/{len(scenarios)}] {sc['id']} ({sc['category']})")
        try:
            rows.append(evaluate_one(sc))
        except Exception as e:  # one API hiccup shouldn't kill the run
            logger.error(f"{sc['id']} failed: {e}")
            rows.append({"id": sc["id"], "category": sc["category"], "error": str(e)})

    summary = summarise(rows, args.label)
    print_report(summary, rows)
    save(rows, summary)


if __name__ == "__main__":
    main()
