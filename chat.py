"""Interactive CLI for the Vince Kaminski digital clone.

    python chat.py                       # interactive chat
    python chat.py --demo                # scripted demo over 7 query types
    python chat.py -q "What is TCP/IP?"  # one-shot
    python chat.py --crew-llm -q "..."   # optional: run the LLM-driven CrewAI crew

Commands inside the chat:
    /name <name>    set how the clone addresses you
    /scores         toggle score/trace display
    /fail <agent>   simulate a failure (rag | style | evaluator | off)
    /stats          session statistics
    /reset          clear conversation memory
    /help, /quit
"""

from __future__ import annotations

import argparse
import logging
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from digital_clone.config import AppConfig  # noqa: E402
from digital_clone.models import PlannerResult  # noqa: E402

DEMO = [
    ("definition", "What is TCP/IP?"),
    ("explanation", "How does virtual memory work?"),
    ("comparison", "What is the difference between a process and a thread?"),
    ("procedural", "How should passwords be stored securely?"),
    ("out_of_domain", "Explain dark matter physics"),
    ("booking_request", "Can we set up a call to discuss this?"),
    ("ambiguous", "Thoughts?"),
]
FAIL_MAP = {"rag": "RAGAgent", "style": "ChatStyleAgent", "evaluator": "EvaluatorAgent"}


def show(r: PlannerResult, scores: bool) -> None:
    print()
    print(r.response_text)
    if scores:
        e = r.evaluation
        line = f"[{r.decision}{' - ' + r.trigger_reason if r.trigger_reason else ''} | {r.total_ms:.0f} ms"
        if e:
            line += (f" | style {e.style_score:.2f} grounded {e.groundedness_score:.2f} "
                     f"confidence {e.confidence_score:.2f} final {e.final_score:.2f} "
                     f"(threshold {e.threshold})")
        print(line + "]")
        if r.errors:
            print("  errors:", "; ".join(r.errors))
    print("-" * 72)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Digital clone CLI")
    ap.add_argument("-q", "--query")
    ap.add_argument("--name", default=None, help="your name (the clone greets you by name)")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--no-scores", action="store_true")
    ap.add_argument("--crew-llm", action="store_true", help="use the LLM-driven CrewAI crew")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.ERROR)

    from digital_clone.pipeline import make_planner

    cfg = AppConfig.load()
    try:
        planner = make_planner(cfg, write_logs=True)
    except Exception as exc:
        print(f"Could not load the clone ({exc}). Run `python run_pipeline.py` first.")
        return 1
    planner.user_name = args.name
    scores = not args.no_scores

    if args.crew_llm:
        from digital_clone.crew import build_crew, default_llm

        if not default_llm():
            print("Set OPENAI_API_KEY or ANTHROPIC_API_KEY to use --crew-llm.")
            return 1
        print(build_crew(planner, args.query or "What is TCP/IP?", args.name).kickoff())
        return 0
    if args.query:
        show(planner.process(args.query), scores)
        return 0
    if args.demo:
        for qtype, q in DEMO:
            print(f"\n>>> ({qtype}) {q}")
            show(planner.process(q, user_name=args.name or "Alex"), scores)
        return 0

    print(f"Digital clone of {cfg.employee.display_name}. Type /help for commands.")
    results: list[PlannerResult] = []
    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, arg = line.partition(" ")
            if cmd in ("/quit", "/exit"):
                break
            if cmd == "/help":
                print(__doc__)
            elif cmd == "/name":
                planner.user_name = arg.strip() or None
                print(f"ok, addressing you as {planner.user_name or '(no name)'}")
            elif cmd == "/scores":
                scores = not scores
                print(f"scores {'on' if scores else 'off'}")
            elif cmd == "/fail":
                arg = arg.strip()
                planner.simulated_failures = set() if arg in ("", "off") else {FAIL_MAP.get(arg, arg)}
                print(f"simulated failures: {planner.simulated_failures or 'none'}")
            elif cmd == "/reset":
                planner.reset()
                print("conversation memory cleared")
            elif cmd == "/stats":
                if results:
                    fb = sum(r.decision == "fallback" for r in results)
                    print(f"{len(results)} queries, fallback rate {fb / len(results):.0%}, "
                          f"mean latency {statistics.mean(r.total_ms for r in results):.0f} ms")
                else:
                    print("no queries yet")
            else:
                print("unknown command, try /help")
            continue
        r = planner.process(line)
        results.append(r)
        show(r, scores)
    return 0


if __name__ == "__main__":
    sys.exit(main())
