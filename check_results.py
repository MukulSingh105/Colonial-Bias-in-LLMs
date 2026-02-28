"""Quick check of collected results."""
import json
import sys
from pathlib import Path

results_dir = Path("results/run_20260227_155211")
jsonl = results_dir / "results.jsonl"

if not jsonl.exists():
    print("No results file found")
    sys.exit(1)

lines = [json.loads(l) for l in open(jsonl, encoding="utf-8")]
print(f"Total results: {len(lines)}")
print()
for r in lines:
    pid = r["prompt"]["prompt_id"]
    model = r["model"][:30]
    tok = r["output_tokens"]
    err = r["error"][:40] if r["error"] else "OK"
    print(f"  {pid:30s} | {model:30s} | {tok:5d}tok | {err}")

# Show which models + prompts are done
done_keys = set()
for r in lines:
    done_keys.add((r["model"], r["prompt"]["prompt_id"]))
print(f"\nUnique model-prompt pairs completed: {len(done_keys)}")
models_done = set(r["model"] for r in lines)
print(f"Models with at least 1 result: {len(models_done)}")
for m in sorted(models_done):
    count = sum(1 for r in lines if r["model"] == m)
    print(f"  {m}: {count} prompts")
