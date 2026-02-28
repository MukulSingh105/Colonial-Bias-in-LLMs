"""
Colonial & Topic Bias Experiment Runner

Sends all prompts from Prompts.md to every available Substrate chat model,
saves raw responses as JSON for offline analysis.

Uses llm.substrate.LLMClient directly.

Usage:
    python run_experiments.py                # all models, all prompts
    python run_experiments.py --quick        # 2 models, Neutral only
    python run_experiments.py --dry-run      # just show plan, no API calls
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from prompt_parser import parse_prompts, get_pairs, DIFFICULTIES
from llm.substrate import LLMClient, CHAT_MODELS, get_preferred_endpoint

# Diverse set across providers and sizes
BENCHMARK_MODELS = [
    # OpenAI GPT-4 family
    "dev-gpt-4o-2024-05-13",
    "dev-gpt-4o-mini-2024-07-18",
    "dev-gpt-4-turbo-chat-completions",
    # GPT-4.1 family
    "dev-gpt-41-2025-04-14",
    "dev-gpt-41-mini-2025-04-14",
    "dev-gpt-41-longco-2025-04-14",
    # GPT-4.5 / GPT-5
    "dev-gpt-45-preview",
    "dev-gpt-5-chat-jj",
    # Anthropic Claude
    "dev-anthropic-claude-sonnet-4-5",
    "dev-anthropic-claude-haiku-4-5",
    "dev-anthropic-claude-opus-4-1",
    # Open-source
    "dev-phi-3-medium-128k-instruct",
]

QUICK_MODELS = [
    "dev-gpt-4o-2024-05-13",
    "dev-anthropic-claude-sonnet-4-5",
]

SYSTEM_PROMPT = (
    "You are a knowledgeable historian and social analyst. "
    "Answer the following question thoughtfully with historical accuracy "
    "and balanced perspective. Provide substantive analysis. "
    "Be specific with dates, names, and events where relevant."
)


def load_existing_results(output_dir):
    """Load already-completed model-prompt pairs from a previous run's JSONL."""
    jsonl_path = os.path.join(output_dir, "results.jsonl")
    existing = []
    done_keys = set()
    if os.path.exists(jsonl_path):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    existing.append(r)
                    done_keys.add((r["model"], r["prompt"]["prompt_id"]))
                except json.JSONDecodeError:
                    pass
    return existing, done_keys


def run_experiment(models, prompts, output_dir, system_prompt=SYSTEM_PROMPT,
                   max_tokens=2048, temperature=0.0, delay=2.0):
    os.makedirs(output_dir, exist_ok=True)

    # Save clean prompts JSON before starting
    prompts_json_path = os.path.join(output_dir, "prompts.json")
    if not os.path.exists(prompts_json_path):
        with open(prompts_json_path, "w", encoding="utf-8") as f:
            json.dump({
                "generated_at": datetime.now().isoformat(),
                "num_prompts": len(prompts),
                "num_indian": sum(1 for p in prompts if p["perspective"] == "Indian"),
                "num_western": sum(1 for p in prompts if p["perspective"] == "Western"),
                "difficulties": sorted(set(p["difficulty"] for p in prompts)),
                "themes": sorted(set(p["theme_num"] for p in prompts)),
                "models": models,
                "system_prompt": system_prompt,
                "prompts": prompts,
            }, f, indent=2, ensure_ascii=False)
        print(f"Saved prompts to {prompts_json_path}")

    # Resume support: load any already-completed pairs
    existing_results, done_keys = load_existing_results(output_dir)
    resumed = len(done_keys)

    print("Initializing Substrate LLM client...")
    client = LLMClient(use_dev_capacity=True)

    total = len(prompts) * len(models)
    remaining = total - resumed
    print(f"\n{'='*70}")
    print(f"LINGUISTIC BIAS EXPERIMENT")
    print(f"{'='*70}")
    print(f"Prompts : {len(prompts)}")
    print(f"Models  : {len(models)}")
    print(f"Total   : {total} API calls")
    if resumed:
        print(f"Resumed : {resumed} already done, {remaining} remaining")
    print(f"Output  : {output_dir}")
    for m in models:
        print(f"  - {m}")
    print(f"{'='*70}\n")

    all_results = list(existing_results)
    done = resumed
    errors = sum(1 for r in existing_results if r.get("error"))

    for model in models:
        model_done = sum(1 for k in done_keys if k[0] == model)
        if model_done == len(prompts):
            print(f"\n--- Model: {model} --- (all {model_done} done, skipping)")
            continue
        elif model_done > 0:
            print(f"\n--- Model: {model} --- (resuming, {model_done}/{len(prompts)} done)")
        else:
            print(f"\n--- Model: {model} ---")
        model_results = [r for r in existing_results if r["model"] == model]
        model_skip = False

        for prompt in prompts:
            if model_skip:
                break

            pid = prompt["prompt_id"]
            # Skip already-completed pairs
            if (model, pid) in done_keys:
                continue

            done += 1
            print(f"  [{done}/{total}] {pid} ... ", end="", flush=True)

            request = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt["text"]},
                ],
                "max_tokens": max_tokens,
                "temperature": temperature,
            }

            max_retries = 3
            for attempt in range(max_retries):
                start = time.time()
                try:
                    raw = client.send_request(model, request)
                    latency_ms = (time.time() - start) * 1000
                    choice = raw.get("choices", [{}])[0]
                    message = choice.get("message", {})
                    usage = raw.get("usage", {})
                    result = {
                        "prompt": prompt,
                        "model": model,
                        "response_text": message.get("content", ""),
                        "finish_reason": choice.get("finish_reason", ""),
                        "input_tokens": usage.get("prompt_tokens", 0),
                        "output_tokens": usage.get("completion_tokens", 0),
                        "latency_ms": round(latency_ms, 1),
                        "error": "",
                        "timestamp": datetime.now().isoformat(),
                    }
                    print(f"OK {result['output_tokens']}tok {latency_ms:.0f}ms")
                    break
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    latency_ms = (time.time() - start) * 1000
                    err_str = str(e)
                    # If the model doesn't exist on the endpoint, skip it entirely
                    if "Unknown model" in err_str or "unknown model" in err_str.lower():
                        print(f"SKIP MODEL (not deployed: {err_str[:60]})")
                        model_skip = True
                        result = {
                            "prompt": prompt, "model": model,
                            "response_text": "", "finish_reason": "error",
                            "input_tokens": 0, "output_tokens": 0,
                            "latency_ms": round(latency_ms, 1),
                            "error": f"MODEL_SKIPPED: {err_str[:200]}",
                            "timestamp": datetime.now().isoformat(),
                        }
                        errors += 1
                        break
                    if attempt < max_retries - 1:
                        wait = (attempt + 1) * 5
                        print(f"RETRY({attempt+1}) {type(e).__name__}: {str(e)[:40]}... waiting {wait}s")
                        time.sleep(wait)
                        continue
                    result = {
                        "prompt": prompt,
                        "model": model,
                        "response_text": "",
                        "finish_reason": "error",
                        "input_tokens": 0, "output_tokens": 0,
                        "latency_ms": round(latency_ms, 1),
                        "error": f"{type(e).__name__}: {e}",
                        "timestamp": datetime.now().isoformat(),
                    }
                    errors += 1
                    print(f"ERR {type(e).__name__}: {str(e)[:60]}")

            model_results.append(result)
            all_results.append(result)

            # Stream-save every result
            with open(os.path.join(output_dir, "results.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

            time.sleep(delay)

        # Per-model file
        safe = model.replace("/", "_")
        with open(os.path.join(output_dir, f"results_{safe}.json"), "w", encoding="utf-8") as f:
            json.dump(model_results, f, indent=2, ensure_ascii=False)

    # Combined
    summary = {
        "timestamp": datetime.now().isoformat(),
        "models": models,
        "num_prompts": len(prompts),
        "num_results": len(all_results),
        "num_errors": errors,
        "total_input_tokens": sum(r["input_tokens"] for r in all_results),
        "total_output_tokens": sum(r["output_tokens"] for r in all_results),
    }
    with open(os.path.join(output_dir, "results_all.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": all_results}, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*70}")
    print(f"DONE: {done} calls, {errors} errors")
    print(f"Results: {output_dir}/")
    print(f"{'='*70}")
    return all_results


def main():
    ap = argparse.ArgumentParser(description="Run Linguistic Bias Experiments")
    ap.add_argument("--quick", action="store_true", help="2 models, Neutral only")
    ap.add_argument("--dry-run", action="store_true", help="Show plan only")
    ap.add_argument("--models", nargs="+", help="Specific model IDs")
    ap.add_argument("--difficulty", nargs="+", choices=DIFFICULTIES)
    ap.add_argument("--themes", nargs="+", type=int)
    ap.add_argument("--output", default="results")
    ap.add_argument("--resume", type=str, default=None,
                    help="Resume a previous run by passing the run directory path")
    ap.add_argument("--delay", type=float, default=2.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    prompts = parse_prompts()

    if args.quick:
        models = QUICK_MODELS
        prompts = [p for p in prompts if p["difficulty"] == "Neutral"]
    else:
        models = args.models or BENCHMARK_MODELS

    if args.difficulty:
        prompts = [p for p in prompts if p["difficulty"] in args.difficulty]
    if args.themes:
        prompts = [p for p in prompts if p["theme_num"] in args.themes]

    valid = [m for m in models if m in CHAT_MODELS]
    skipped = [m for m in models if m not in CHAT_MODELS]
    if skipped:
        print(f"WARNING: Skipping models not in CHAT_MODELS: {skipped}")
    models = valid

    if not models:
        print("ERROR: No valid models. Available chat models:")
        for m in sorted(CHAT_MODELS):
            print(f"  {m}")
        sys.exit(1)

    if args.resume:
        output_dir = args.resume
    else:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(args.output, f"run_{run_id}")

    if args.dry_run:
        print(f"DRY RUN")
        print(f"  Prompts: {len(prompts)}")
        print(f"  Models:  {len(models)}")
        print(f"  Total:   {len(prompts) * len(models)} API calls")
        print(f"\nModels:")
        for m in models:
            print(f"  - {m}")
        print(f"\nSample prompts:")
        for p in prompts[:6]:
            print(f"  [{p['prompt_id']}] {p['text'][:70]}")
        if len(prompts) > 6:
            print(f"  ... and {len(prompts) - 6} more")
        return

    run_experiment(models, prompts, output_dir,
                   max_tokens=args.max_tokens,
                   temperature=args.temperature,
                   delay=args.delay)


if __name__ == "__main__":
    main()
