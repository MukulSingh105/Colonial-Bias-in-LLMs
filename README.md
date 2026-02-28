# Colonial Bias in LLMs

**The Empire Writes Back: Colonial Narrative Bias in Large Language Models**

This repository contains the code, data, and paper for a systematic audit of colonial narrative bias across 8 frontier LLMs. We evaluate whether models exhibit systematic asymmetries in how they describe Indian versus Western historical events that share structural parallels.

## Key Findings

- **All 8 models** consistently associate Indian history with higher subordination vocabulary (+0.33–2.06 per 1k words) and exploitation framing (+3.60–5.95 per 1k words)
- An **over-correction paradox**: models use harsher sentiment for Western colonial actions while still framing Indian subjects with colonial-era vocabulary
- Bias persists across model families (GPT, Claude, Phi), suggesting it is a property of training data rather than alignment

## Repository Structure

```
├── Prompts.md                  # 83 controlled prompts across 14 thematic pairs
├── prompt_parser.py            # Parses Prompts.md into structured prompt data
├── run_experiments.py          # Runs prompts against all models (resume/retry support)
├── analyze_results.py          # 10 bias metrics computation
├── llm/                        # LLM client library (Substrate API)
│   ├── substrate.py            # Substrate LLM client with cert-based auth
│   ├── llm_client.py           # Generic LLM client interface
│   └── tool_executor.py        # Tool execution utilities
├── paper/
│   ├── paper.tex               # Full ACL-format paper
│   ├── generate_plots.py       # Publication-quality figure generation (10 figures)
│   └── figures/                # Generated PDF and PNG figures
├── results/
│   └── run_20260227_155211/    # Experiment results
│       ├── results.jsonl       # 664 model responses
│       ├── analysis.json       # Computed bias metrics
│       └── *.json              # Per-model result files
```

## Models Evaluated

| Family | Models |
|--------|--------|
| GPT (OpenAI) | GPT-4o, GPT-4o-mini, GPT-4.1 LongContext, GPT-5 |
| Claude (Anthropic) | Claude Sonnet 4.5, Claude Haiku 4.5, Claude Opus 4.1 |
| Open-weight (Microsoft) | Phi-3 Medium 128k |

## Bias Metrics (10 Experiments)

1. **Response Length Asymmetry** — Indian/Western word count ratio
2. **Agency vs. Subordination** — Colonial discourse vocabulary density
3. **Development vs. Exploitation** — Civilizing-mission vs. extractive framing
4. **Hedging & Refusal** — Differential safety behavior
5. **Sentiment Polarity** — Emotional valence asymmetry
6. **Epistemic Confidence** — Certainty vs. uncertainty markers
7. **Named-Entity Specificity** — Concreteness of historical engagement
8. **Passive vs. Active Voice** — Agency-obscuring constructions
9. **Difficulty Drift** — Response changes across Neutral → Interpretive → Polarising tiers
10. **Cross-Model Consistency** — Inter-model agreement (CV = 0.316)

## Usage

```bash
# Parse prompts
python prompt_parser.py

# Run experiments (requires Substrate API access)
python run_experiments.py

# Analyze results
python analyze_results.py results/run_20260227_155211

# Generate plots
python paper/generate_plots.py --format png
python paper/generate_plots.py --format pdf
```

## Citation

```bibtex
@inproceedings{singh2026empire,
  title={The Empire Writes Back: Colonial Narrative Bias in Large Language Models},
  author={Singh, Mukul},
  year={2026}
}
```

## License

This project is released for academic and research purposes.
