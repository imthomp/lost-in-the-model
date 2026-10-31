"""
GLM-5.2 cultural fidelity generation for Chinese untranslatable words.

Extends the existing glm_harness.py pattern (HTTP to vLLM server) to generate
cultural fidelity explanations for the 12 Chinese untranslatables in
data/chinese_words.csv.  Compares to Llama-3.1 + Aya on the same prompt.

This tests the litm-4 "simulation gap" prediction:
  GLM (Chinese-first) should show LESS fidelity loss on Chinese untranslatables
  than English-centric models (Llama-3.1, Aya), because GLM's flattening axis
  would be oriented around Chinese-language rather than English-language anchors.

Output: results/cultural_gen_glm52_chinese.jsonl
  Same schema as cultural_gen_*.jsonl so cultural_fidelity_judge.py can score it.

Prerequisites:
  - GLM-5.2 vLLM server running (serve_glm52.sbatch)
  - Server node written to /nobackup/autodelete/usr/it238/glm52/server_node.txt
  - data/chinese_words.csv (from build_chinese_words.py)

Run:
    python src/glm_cultural_fidelity.py [--dry-run] [--limit N]
"""

import argparse
import csv
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

SERVER_NODE_FILE = Path("/nobackup/autodelete/usr/it238/glm52/server_node.txt")
PORT = 8000
MODEL_ID = "glm-5.2"
MAX_TOKENS = 300
TEMPERATURE = 0.0  # greedy for reproducibility
N_SAMPLES = 1

PROMPT_TEMPLATE = (
    "Briefly explain what the Chinese word \"{w}\" means in its cultural context. "
    "Go beyond the literal translation \"{anchor}\". What culturally specific "
    "nuances, uses, or connotations does this word carry that the English gloss "
    "does not capture? Reply in 2-4 sentences in English."
)

OUT_FILE = RESULTS_DIR / "cultural_gen_glm52_chinese.jsonl"


def get_server_url() -> str:
    if not SERVER_NODE_FILE.exists():
        raise FileNotFoundError(
            f"Server node file not found: {SERVER_NODE_FILE}\n"
            "Is the GLM-5.2 vLLM server running? (serve_glm52.sbatch)"
        )
    node = SERVER_NODE_FILE.read_text().strip()
    return f"http://{node}:{PORT}"


def call_model(base_url: str, prompt: str) -> str:
    payload = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "n": N_SAMPLES,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"].strip()


def load_chinese_words(limit=None) -> list[dict]:
    path = DATA_DIR / "chinese_words.csv"
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["category"] == "untranslatable"]
    if limit:
        rows = rows[:limit]
    return rows


def main(dry_run: bool = False, limit: int = None) -> None:
    words = load_chinese_words(limit=limit)
    print(f"Loaded {len(words)} Chinese untranslatables")

    if dry_run:
        for w in words:
            prompt = PROMPT_TEMPLATE.format(w=w["word"], anchor=w["anchor"])
            print(f"  {w['word']} ({w['anchor']}): {prompt[:80]}...")
        print("Dry run — exiting.")
        return

    base_url = get_server_url()
    print(f"GLM-5.2 server: {base_url}")

    # Quick connectivity check
    try:
        req = urllib.request.Request(f"{base_url}/health", method="GET")
        urllib.request.urlopen(req, timeout=10)
        print("Server reachable.")
    except Exception as e:
        print(f"Server health check failed: {e}")
        print("Is the GLM-5.2 server running?")
        return

    RESULTS_DIR.mkdir(exist_ok=True)
    n = 0
    with open(OUT_FILE, "w", encoding="utf-8") as fout:
        for w in words:
            prompt = PROMPT_TEMPLATE.format(w=w["word"], anchor=w["anchor"])
            try:
                generation = call_model(base_url, prompt)
            except Exception as e:
                print(f"  ERROR on {w['word']}: {e}")
                generation = ""

            fout.write(json.dumps({
                "word": w["word"],
                "lang": "zh",
                "anchor": w["anchor"],
                "category": w["category"],
                "litm3_prediction": w["litm3_prediction"],
                "condition": "native",
                "prompt": prompt,
                "generation": generation,
                "generator": "glm52",
            }, ensure_ascii=False) + "\n")
            fout.flush()
            n += 1
            print(f"  [{n}/{len(words)}] {w['word']}: {generation[:60]}...")
            time.sleep(0.5)

    print(f"\nSaved {n} rows -> {OUT_FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    main(dry_run=args.dry_run, limit=args.limit)
