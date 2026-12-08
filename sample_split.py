#!/usr/bin/env python3
"""Day 1: draw dev/test samples from corpus.db and export annotation files.
Runs ONCE. The split is stored in the DB and never reshuffled (prevents leakage)."""
import argparse, csv, os, random, sqlite3

EXCLUDE = {"Review", "Systematic Review", "Meta-Analysis", "Editorial", "Comment",
           "Letter", "Case Reports", "Guideline", "Practice Guideline", "News"}
GOLD_COLS = ["pmid", "subject", "subject_type", "predicate", "object", "object_type", "polarity",
             "comparator", "sample_matrix", "assay_platform", "disease_phase", "disease_subtype",
             "evidence_sentence"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="corpus.db")
    ap.add_argument("--n-dev", type=int, default=5)
    ap.add_argument("--n-test", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-chars", type=int, default=600)
    a = ap.parse_args()

    con = sqlite3.connect(a.db)
    if con.execute("SELECT COUNT(*) FROM raw_abstracts WHERE split IS NOT NULL").fetchone()[0]:
        raise SystemExit("A split already exists. Not reshuffling (this protects the test set).")

    rows = con.execute("SELECT pmid, title, abstract_text, pub_types FROM raw_abstracts "
                       "ORDER BY pmid").fetchall()
    cands = [r for r in rows
             if len(r[2]) >= a.min_chars and not (set(r[3].split("|")) & EXCLUDE)]
    print(f"{len(rows)} abstracts in corpus, {len(cands)} eligible (primary-study types, >= {a.min_chars} chars).")
    need = a.n_dev + a.n_test
    if len(cands) < need:
        raise SystemExit(f"Need {need}, only {len(cands)} eligible. Ingest more abstracts.")

    chosen = random.Random(a.seed).sample(cands, need)
    dev, test = chosen[:a.n_dev], chosen[a.n_dev:]
    for split, group in (("dev", dev), ("test", test)):
        con.executemany("UPDATE raw_abstracts SET split=? WHERE pmid=?", [(split, r[0]) for r in group])
    con.commit()

    with open("abstracts_to_annotate.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["split", "pmid", "title", "abstract_text"])
        for split, group in (("test", test), ("dev", dev)):
            for r in group: w.writerow([split, r[0], r[1], r[2]])
    if not os.path.exists("gold_assertions.csv"):
        with open("gold_assertions.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(GOLD_COLS)
    print(f"seed={a.seed}: {len(dev)} dev, {len(test)} test. Wrote abstracts_to_annotate.csv and gold_assertions.csv")
    print("NEXT: annotate the TEST abstracts in gold_assertions.csv BEFORE running the extractor on them.")

if __name__ == "__main__":
    main()
