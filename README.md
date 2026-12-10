# Prompt Evaluation Harness

Automatically tests a prompt library across two AI models, scores outputs, and flags regressions when a prompt changes.

## How it works
1. `prompts.json` holds your prompt templates (`{vars}` are filled from tests).
2. `tests.json` holds test cases with checks: `contains_any`, `not_contains`, `max_words`, `regex`.
3. Each output gets a score (share of checks passed).
4. `--save-baseline` stores scores. Later runs compare against it; any drop is flagged and the script exits with code 1.

## Run
```bash
export ANTHROPIC_API_KEY=...   # and/or OPENAI_API_KEY
python harness.py --models anthropic openai --save-baseline
# edit a prompt in prompts.json, then:
python harness.py --models anthropic openai
```
No keys? Demo offline: `python harness.py --models mock mock2 --save-baseline`

No dependencies beyond Python 3.8+.
