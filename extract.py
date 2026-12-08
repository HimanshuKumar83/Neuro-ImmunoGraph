#!/usr/bin/env python3
"""Day 1: LLM extraction for the pilot. Two modes on the SAME model:
  --mode schema    controlled vocabulary in the prompt + Pydantic validation (our method)
  --mode freetext  same task in plain language, no vocabulary, no validation (baseline)
Raw model output is always saved. Providers: groq, gemini (set GROQ_API_KEY / GEMINI_API_KEY).
You must pass --model explicitly so the exact model ID is recorded with every result."""
import argparse, datetime as dt, json, os, re, sqlite3, sys, time
from pathlib import Path
import requests
from pydantic import ValidationError
from schema import Assertion


def _load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

SCHEMA_PROMPT = """You extract findings from ONE PubMed abstract about neuroimmunology biomarkers.
Return ONLY a JSON object: {"assertions": [ ... ]}. Each assertion has exactly these fields:
subject (string, as written), subject_type ("Cytokine" for cytokines/chemokines, else "Biomarker"),
predicate (LEVEL_CHANGE_IN | MODULATED_BY | SECRETED_BY | ASSOCIATED_WITH_OUTCOME),
object (string, as written), object_type (Disease | Treatment | CellType),
polarity (LEVEL_CHANGE_IN and MODULATED_BY: increased | decreased | no_change; ASSOCIATED_WITH_OUTCOME: positive | negative | none; SECRETED_BY: none),
comparator (healthy_controls | other_disease_controls | disease_phase_comparison | pre_vs_post_treatment | other | not_reported),
sample_matrix (CSF | serum | plasma | other | not_reported),
assay_platform (ELISA | multiplex | SIMOA | other | not_reported),
disease_phase (relapse | remission | acute | progressive | stable | not_reported),
disease_subtype (short text or "not_reported"),
evidence_sentence (the exact sentence from the abstract supporting it, copied verbatim).
Rules: only findings reported by THIS study (not background knowledge); one assertion per result;
use "not_reported" whenever the abstract does not state a context value - never guess or use outside knowledge;
no_change only if the abstract states no significant difference; do not infer causation.
disease_phase ONLY if the abstract explicitly states relapse, remission, acute, progressive, or stable for the measured group (RRMS/SPMS/PPMS are disease_subtype, NOT disease_phase; "newly diagnosed" is NOT a disease_subtype, use "not_reported").
Healthy controls and other control groups belong in comparator, NEVER in object.
If several sample types (e.g. CSF and serum) are measured and reported separately, emit one assertion per sample_matrix.
If there are no findings, return {"assertions": []}."""

FREETEXT_PROMPT = """Read this PubMed abstract about neuroimmunology. List the relationships it reports between
cytokines/biomarkers and diseases, treatments or cell types. For each, give the two entities, the relationship,
whether the level went up, down or did not change, what it was compared with, the sample type (e.g. CSF or serum),
the assay used, the disease phase and the disease subtype if stated, and the supporting sentence.
Return the result as JSON: {"assertions": [ ... ]}."""

def call_llm(provider, model, system, user, key):
    for attempt in range(6):
        try:
            if provider == "groq":
                r = requests.post("https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"}, timeout=120,
                    json={"model": model, "temperature": 0,
                          "response_format": {"type": "json_object"},
                          "messages": [{"role": "system", "content": system},
                                       {"role": "user", "content": user}]})
                if r.status_code == 200:
                    return r.json()["choices"][0]["message"]["content"]
            else:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    headers={"x-goog-api-key": key}, timeout=120,
                    json={"systemInstruction": {"parts": [{"text": system}]},
                          "contents": [{"parts": [{"text": user}]}],
                          "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}})
                if r.status_code == 200:
                    return r.json()["candidates"][0]["content"]["parts"][0]["text"]
            print(f"  HTTP {r.status_code}: {r.text[:200]}", file=sys.stderr)
        except requests.RequestException as e:
            print(f"  network error: {e}", file=sys.stderr)
        time.sleep(min(60, 5 * 2 ** attempt))  # backoff, covers rate limits
    raise RuntimeError("LLM call failed after retries")

def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()

def parse_schema_mode(raw, abstract):
    """Validate each assertion separately; keep the valid ones, log the rest."""
    try:
        items = json.loads(raw).get("assertions", [])
    except (json.JSONDecodeError, AttributeError):
        return [], ["unparseable JSON"]
    valid, errors, ab = [], [], norm(abstract)
    for it in items:
        try:
            a = Assertion.model_validate(it).model_dump()
            a["evidence_verbatim"] = norm(a["evidence_sentence"]) in ab
            valid.append(a)
        except ValidationError as e:
            errors.append(str(e.errors()[0]["msg"]) + " | " + str(it)[:120])
    return valid, errors

def main():
    _load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="corpus.db")
    ap.add_argument("--split", choices=["dev", "test", "all"], required=True)
    ap.add_argument("--mode", choices=["schema", "freetext"], required=True)
    ap.add_argument("--provider", choices=["groq", "gemini"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--sleep", type=float, default=2.0, help="seconds between calls (free-tier limits)")
    ap.add_argument("--allow-test", action="store_true")
    a = ap.parse_args()

    if a.split in ("test", "all"):
        gold = "gold_assertions.csv"
        if not a.allow_test or not os.path.exists(gold) or sum(1 for _ in open(gold, encoding="utf-8")) < 2:
            raise SystemExit("Refusing to run on TEST/ALL: finish gold annotation first, then pass --allow-test. "
                             "Run the test set ONCE per configuration, after prompts are frozen.")
    key = os.environ.get("GROQ_API_KEY" if a.provider == "groq" else "GEMINI_API_KEY")
    if not key: raise SystemExit("Set the API key environment variable first.")

    out = a.out or f"extractions_{a.split}_{a.mode}_{a.provider}.jsonl"
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["pmid"] for l in open(out, encoding="utf-8")}
    con = sqlite3.connect(a.db)
    if a.split == "all":
        rows = con.execute("SELECT pmid, title, abstract_text FROM raw_abstracts ORDER BY pmid").fetchall()
    else:
        rows = con.execute("SELECT pmid, title, abstract_text FROM raw_abstracts WHERE split=? ORDER BY pmid",
                           (a.split,)).fetchall()
    system = SCHEMA_PROMPT if a.mode == "schema" else FREETEXT_PROMPT
    with open(out, "a", encoding="utf-8") as f:
        for pmid, title, abstract in rows:
            if pmid in done: continue
            raw = call_llm(a.provider, a.model, system, f"Title: {title}\n\nAbstract:\n{abstract}", key)
            rec = {"pmid": pmid, "mode": a.mode, "provider": a.provider, "model": a.model,
                   "split": a.split, "time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                   "raw": raw}
            if a.mode == "schema":
                valid, errors = parse_schema_mode(raw, abstract)
                first_pass_rejected = len(errors)
                if errors:
                    repair_user = (
                        f"Title: {title}\n\nAbstract:\n{abstract}\n\n"
                        f"Your previous JSON had validation errors:\n"
                        + "\n".join(f"- {e}" for e in errors)
                        + "\n\nFix ONLY the invalid fields using the exact allowed schema values and return the full corrected JSON object."
                    )
                    raw_retry = call_llm(a.provider, a.model, system, repair_user, key)
                    valid_retry, errors_retry = parse_schema_mode(raw_retry, abstract)
                    rec["raw_retry"] = raw_retry
                    valid, errors = valid_retry, errors_retry
                rec["assertions"], rec["errors"] = valid, errors
                rec["first_pass_rejected"] = first_pass_rejected
                rec["final_rejected"] = len(errors)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            print(f"{pmid}: ok" + (f" ({len(rec['assertions'])} valid, first_rejected={rec['first_pass_rejected']}, final_rejected={rec['final_rejected']})"
                                  if a.mode == "schema" else ""))
            time.sleep(a.sleep)
    print(f"Saved to {out}")

if __name__ == "__main__":
    main()
