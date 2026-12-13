"""Walk one query through the agent design patterns used by the clone.

Mirrors the course notebook (perceive -> plan -> act -> observe, critic,
stop signals) and the AI-Agent-Design-Patterns repo (Planning, Tool Use,
Reflection) on the real system. Run after `python run_pipeline.py`:

    python examples/pattern_walkthrough.py "What is a mutex?"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from digital_clone.config import AppConfig  # noqa: E402
from digital_clone.pipeline import make_planner  # noqa: E402

query = sys.argv[1] if len(sys.argv) > 1 else "Explain quantum computing"
planner = make_planner(AppConfig.load())

print("PLANNING pattern - validated DAG with acceptance tests:")
for name in planner.plan.order:
    node = planner.plan.nodes[name]
    print(f"  {name:9s} by {node.agent:15s} deps={sorted(node.depends_on) or '-'}: {node.description}")

print("\nTOOL USE pattern - schema-validated tools:")
for t in planner.tools.tools.values():
    print(f"  {t.name:20s} input={t.input_model.__name__:13s} {t.description}")

result = planner.process(query, user_name="Alex")
print(f"\nTRACE for {query!r} (perceive -> plan -> act -> observe -> critique -> decide):")
for e in result.trace:
    print(f"  [{e['stage']:8s}] {e['agent']:15s} {e['detail']}  ({e['ms']} ms)")
print(f"\nREFLECTION retries: {result.reflections}   tool success rate: "
      f"{planner.tools.success_rate():.0%}   total {result.total_ms:.1f} ms")
print("\n" + result.response_text)
