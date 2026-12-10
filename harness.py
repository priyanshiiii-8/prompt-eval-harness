#!/usr/bin/env python3
"""Prompt evaluation harness.

Runs a prompt library against test cases on two AI models, scores each output
with simple checks, and flags regressions against a saved baseline.

Usage:
  python harness.py --models anthropic openai --save-baseline   # first run
  python harness.py --models anthropic openai                   # after editing a prompt
  python harness.py --models mock mock2                         # offline demo, no API keys

Env vars: ANTHROPIC_API_KEY, OPENAI_API_KEY
          ANTHROPIC_MODEL (default claude-sonnet-4-5), OPENAI_MODEL (default gpt-4o-mini)
Exit code 1 if any regression is found (handy for CI).
"""
import argparse, hashlib, json, os, re, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).parent
BASELINE = HERE / "baseline.json"
RESULTS = HERE / "results"


# ---------- model providers ----------
def _post(url, headers, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), headers, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def call_anthropic(prompt):
    data = _post(
        "https://api.anthropic.com/v1/messages",
        {"x-api-key": os.environ["ANTHROPIC_API_KEY"],
         "anthropic-version": "2023-06-01", "content-type": "application/json"},
        {"model": os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5"),
         "max_tokens": 300, "messages": [{"role": "user", "content": prompt}]},
    )
    return "".join(b.get("text", "") for b in data["content"]).strip()


def call_openai(prompt):
    data = _post(
        "https://api.openai.com/v1/chat/completions",
        {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
         "content-type": "application/json"},
        {"model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
         "messages": [{"role": "user", "content": prompt}]},
    )
    return data["choices"][0]["message"]["content"].strip()


def call_mock(prompt):
    """Offline stand-in so the harness can be demoed without API keys."""
    p = prompt.lower()
    if "sentiment" in p:
        return "negative" if any(w in p for w in ("terrible", "broke")) else "positive"
    if "email" in p:
        m = re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", prompt)
        return m.group(0) if m else "none"
    return "Python is a readable language used in web, data science and automation."


def call_mock2(prompt):
    # Slightly worse "model" to show differing scores and regressions.
    out = call_mock(prompt)
    return "Sure! Here you go: " + out if "email" in prompt.lower() else out


PROVIDERS = {"anthropic": call_anthropic, "openai": call_openai,
             "mock": call_mock, "mock2": call_mock2}


# ---------- scoring ----------
def score(output, checks):
    """Return (score 0..1, list of failed check names)."""
    out, failed, total = output.lower(), [], 0
    if "contains_any" in checks:
        total += 1
        if not any(s.lower() in out for s in checks["contains_any"]):
            failed.append("contains_any")
    if "not_contains" in checks:
        total += 1
        if any(s.lower() in out for s in checks["not_contains"]):
            failed.append("not_contains")
    if "max_words" in checks:
        total += 1
        if len(output.split()) > checks["max_words"]:
            failed.append("max_words")
    if "regex" in checks:
        total += 1
        if not re.search(checks["regex"], output.strip()):
            failed.append("regex")
    return (1.0 if total == 0 else (total - len(failed)) / total), failed


def fingerprint(template):
    return hashlib.sha1(template.encode()).hexdigest()[:8]


# ---------- main ----------
def run(models, prompts, tests):
    rows = []
    for t in tests:
        template = prompts[t["prompt_id"]]
        prompt = template.format(**t["vars"])
        for m in models:
            try:
                output = PROVIDERS[m](prompt)
            except Exception as e:  # keep going if one call fails
                output = f"[ERROR] {e}"
            s, failed = score(output, t["checks"])
            rows.append({"key": f'{t["id"]}|{m}', "test": t["id"], "model": m,
                         "prompt_id": t["prompt_id"], "prompt_hash": fingerprint(template),
                         "output": output, "score": s, "failed": failed})
            time.sleep(0.1)
    return rows


def compare(rows, baseline, threshold):
    regressions = []
    for r in rows:
        b = baseline.get(r["key"])
        if b and r["score"] < b["score"] - threshold:
            regressions.append((r, b))
    return regressions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs=2, default=["anthropic", "openai"], choices=PROVIDERS)
    ap.add_argument("--prompts", default=str(HERE / "prompts.json"))
    ap.add_argument("--tests", default=str(HERE / "tests.json"))
    ap.add_argument("--threshold", type=float, default=0.0,
                    help="allowed score drop before flagging (default 0)")
    ap.add_argument("--save-baseline", action="store_true")
    a = ap.parse_args()

    prompts = {p["id"]: p["template"] for p in json.loads(Path(a.prompts).read_text())}
    tests = json.loads(Path(a.tests).read_text())
    rows = run(a.models, prompts, tests)

    RESULTS.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (RESULTS / f"run-{stamp}.json").write_text(json.dumps(rows, indent=2))

    print(f"\n{'test':<10}{'model':<11}{'score':<7}failed")
    for r in rows:
        print(f"{r['test']:<10}{r['model']:<11}{r['score']:<7.2f}{','.join(r['failed']) or '-'}")
    for m in a.models:
        avg = sum(r["score"] for r in rows if r["model"] == m) / max(1, sum(r["model"] == m for r in rows))
        print(f"avg {m}: {avg:.2f}")

    if a.save_baseline:
        BASELINE.write_text(json.dumps({r["key"]: r for r in rows}, indent=2))
        print("\nBaseline saved.")
        return 0

    if not BASELINE.exists():
        print("\nNo baseline yet. Run again with --save-baseline.")
        return 0

    regs = compare(rows, json.loads(BASELINE.read_text()), a.threshold)
    if not regs:
        print("\nNo regressions vs baseline.")
        return 0
    print(f"\n⚠ {len(regs)} REGRESSION(S) detected:")
    for r, b in regs:
        changed = " (prompt changed)" if r["prompt_hash"] != b["prompt_hash"] else ""
        print(f"  {r['test']} on {r['model']}: {b['score']:.2f} -> {r['score']:.2f}{changed}")
        print(f"    failed: {', '.join(r['failed'])}\n    output: {r['output'][:100]!r}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
