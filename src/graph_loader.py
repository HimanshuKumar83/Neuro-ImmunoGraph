"""Neo4j graph loader for context-qualified assertions (Section 6.5).

Schema:
  (:Cytokine|:Biomarker {entity_id, name}) <-[:SUBJECT]- (:Assertion) -[:OBJECT]-> (:Disease|:Treatment|:CellType {entity_id, name})
  (:Assertion)-[:REPORTED_IN]->(:Publication {pmid, year, journal, pub_types, title})
  (:Assertion {assertion_id, predicate, polarity, comparator, sample_matrix, assay_platform,
               disease_phase, disease_subtype, evidence_sentence, extracted_at, model_version})

Idempotency:
  ``assertion_id`` is the SHA-256 hash of
  ``(pmid, subject_id, predicate, object_id, polarity, sample_matrix,
     assay_platform, disease_phase, disease_subtype, comparator, evidence_sentence)``.
  Uniqueness constraints on ``entity_id``, ``pmid``, and ``assertion_id`` plus
  ``MERGE`` ensure repeated loads produce identical node/edge counts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shlex
import sqlite3
import sys
from pathlib import Path
from typing import Any, Optional

from neo4j import GraphDatabase
from pydantic import ValidationError

from schema import Assertion
from src.ledger import append_ledger, load_config
from src.normalize import AliasIndex, load_aliases

SUBJECT_LABELS = ("Cytokine", "Biomarker")
OBJECT_LABELS = ("Disease", "Treatment", "CellType")
ALL_ENTITY_LABELS = SUBJECT_LABELS + OBJECT_LABELS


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


def compute_assertion_id(
    pmid: str,
    subject_id: str,
    predicate: str,
    object_id: str,
    polarity: str,
    sample_matrix: str,
    assay_platform: str,
    disease_phase: str,
    disease_subtype: str,
    comparator: str,
    evidence_sentence: str,
) -> str:
    """Deterministic SHA-256 ID for idempotent Assertion MERGE."""
    payload = "|".join(
        [
            pmid.strip(),
            subject_id.strip(),
            predicate.strip().upper(),
            object_id.strip(),
            polarity.strip().lower(),
            sample_matrix.strip().lower(),
            assay_platform.strip().lower(),
            disease_phase.strip().lower(),
            disease_subtype.strip().lower(),
            comparator.strip().lower(),
            evidence_sentence.strip(),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_and_prepare_records(
    jsonl_path: str | Path,
    index: AliasIndex,
    pub_meta_by_pmid: Optional[dict[str, dict[str, Any]]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Validate JSONL assertions and normalize entities.

    Returns ``(valid_records, rejected_rows)``.
    """
    p = Path(jsonl_path)
    if not p.exists() or p.stat().st_size == 0:
        raise SystemExit(f"Input JSONL missing or empty: {p}")

    pub_meta_by_pmid = pub_meta_by_pmid or {}
    valid_records: list[dict[str, Any]] = []
    rejects: list[dict[str, str]] = []

    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            pmid = str(rec.get("pmid", "")).strip()
            extracted_at = str(rec.get("time") or "").strip()
            model_version = str(rec.get("model") or "").strip()

            pub_meta = pub_meta_by_pmid.get(pmid, {})
            pub_info = {
                "pmid": pmid,
                "year": pub_meta.get("pub_year") or rec.get("year"),
                "journal": pub_meta.get("journal") or rec.get("journal") or "",
                "pub_types": pub_meta.get("pub_types") or rec.get("pub_types") or "",
                "title": pub_meta.get("title") or rec.get("title") or "",
            }

            for item in rec.get("assertions") or []:
                if not extracted_at or not model_version:
                    rejects.append(
                        {
                            "pmid": pmid,
                            "reason": "missing_provenance (extracted_at or model_version)",
                            "raw_assertion": json.dumps(item, ensure_ascii=False),
                        }
                    )
                    continue

                try:
                    validated = Assertion.model_validate(item)
                except ValidationError as exc:
                    rejects.append(
                        {
                            "pmid": pmid,
                            "reason": f"schema_validation: {exc.errors()[0]['msg']}",
                            "raw_assertion": json.dumps(item, ensure_ascii=False),
                        }
                    )
                    continue

                subj_id = index.normalize(validated.subject, validated.subject_type) or index.normalize(validated.subject)
                obj_id = index.normalize(validated.object, validated.object_type) or index.normalize(validated.object)
                if subj_id is None or obj_id is None:
                    missing = []
                    if subj_id is None:
                        missing.append(f"subject={validated.subject!r}")
                    if obj_id is None:
                        missing.append(f"object={validated.object!r}")
                    rejects.append(
                        {
                            "pmid": pmid,
                            "reason": "unnormalized_entity: " + ", ".join(missing),
                            "raw_assertion": json.dumps(item, ensure_ascii=False),
                        }
                    )
                    continue

                subj_entry = index.entries[subj_id]
                obj_entry = index.entries[obj_id]
                aid = compute_assertion_id(
                    pmid=pmid,
                    subject_id=subj_id,
                    predicate=validated.predicate,
                    object_id=obj_id,
                    polarity=validated.polarity,
                    sample_matrix=validated.sample_matrix,
                    assay_platform=validated.assay_platform,
                    disease_phase=validated.disease_phase,
                    disease_subtype=validated.disease_subtype,
                    comparator=validated.comparator,
                    evidence_sentence=validated.evidence_sentence,
                )

                valid_records.append(
                    {
                        "assertion_id": aid,
                        "pmid": pmid,
                        "subject_id": subj_id,
                        "subject_name": subj_entry.preferred_name,
                        "subject_label": subj_entry.entity_type,
                        "object_id": obj_id,
                        "object_name": obj_entry.preferred_name,
                        "object_label": obj_entry.entity_type,
                        "predicate": validated.predicate,
                        "polarity": validated.polarity,
                        "comparator": validated.comparator,
                        "sample_matrix": validated.sample_matrix,
                        "assay_platform": validated.assay_platform,
                        "disease_phase": validated.disease_phase,
                        "disease_subtype": validated.disease_subtype,
                        "evidence_sentence": validated.evidence_sentence,
                        "extracted_at": extracted_at,
                        "model_version": model_version,
                        "publication": pub_info,
                    }
                )

    return valid_records, rejects


def ensure_constraints(driver: Any, database: str = "neo4j") -> None:
    """Create uniqueness constraints for entities, publications, and assertions."""
    stmts = [
        "CREATE CONSTRAINT assertion_id_unique IF NOT EXISTS FOR (a:Assertion) REQUIRE a.assertion_id IS UNIQUE",
        "CREATE CONSTRAINT publication_pmid_unique IF NOT EXISTS FOR (p:Publication) REQUIRE p.pmid IS UNIQUE",
    ]
    for lbl in ALL_ENTITY_LABELS:
        stmts.append(
            f"CREATE CONSTRAINT {lbl.lower()}_id_unique IF NOT EXISTS FOR (n:{lbl}) REQUIRE n.entity_id IS UNIQUE"
        )
    with driver.session(database=database) as session:
        for stmt in stmts:
            session.run(stmt).consume()


def load_records_to_neo4j(
    driver: Any,
    records: list[dict[str, Any]],
    database: str = "neo4j",
    clear_first: bool = False,
) -> None:
    """Idempotently MERGE validated assertion records into Neo4j."""
    ensure_constraints(driver, database=database)
    with driver.session(database=database) as session:
        if clear_first:
            session.run("MATCH (n) DETACH DELETE n").consume()

        for rec in records:
            s_lbl = rec["subject_label"]
            o_lbl = rec["object_label"]
            if s_lbl not in SUBJECT_LABELS:
                raise ValueError(f"Unexpected subject label: {s_lbl}")
            if o_lbl not in OBJECT_LABELS:
                raise ValueError(f"Unexpected object label: {o_lbl}")

            query = f"""
            MERGE (s:{s_lbl} {{entity_id: $subject_id}})
              ON CREATE SET s.name = $subject_name
            MERGE (o:{o_lbl} {{entity_id: $object_id}})
              ON CREATE SET o.name = $object_name
            MERGE (p:Publication {{pmid: $pmid}})
              ON CREATE SET p.year = $pub_year,
                            p.journal = $pub_journal,
                            p.pub_types = $pub_types,
                            p.title = $pub_title
            MERGE (a:Assertion {{assertion_id: $assertion_id}})
              ON CREATE SET a.predicate = $predicate,
                            a.polarity = $polarity,
                            a.comparator = $comparator,
                            a.sample_matrix = $sample_matrix,
                            a.assay_platform = $assay_platform,
                            a.disease_phase = $disease_phase,
                            a.disease_subtype = $disease_subtype,
                            a.evidence_sentence = $evidence_sentence,
                            a.extracted_at = $extracted_at,
                            a.model_version = $model_version
            MERGE (a)-[:SUBJECT]->(s)
            MERGE (a)-[:OBJECT]->(o)
            MERGE (a)-[:REPORTED_IN]->(p)
            """
            pub = rec["publication"]
            session.run(
                query,
                subject_id=rec["subject_id"],
                subject_name=rec["subject_name"],
                object_id=rec["object_id"],
                object_name=rec["object_name"],
                pmid=rec["pmid"],
                pub_year=pub.get("year"),
                pub_journal=pub.get("journal", ""),
                pub_types=pub.get("pub_types", ""),
                pub_title=pub.get("title", ""),
                assertion_id=rec["assertion_id"],
                predicate=rec["predicate"],
                polarity=rec["polarity"],
                comparator=rec["comparator"],
                sample_matrix=rec["sample_matrix"],
                assay_platform=rec["assay_platform"],
                disease_phase=rec["disease_phase"],
                disease_subtype=rec["disease_subtype"],
                evidence_sentence=rec["evidence_sentence"],
                extracted_at=rec["extracted_at"],
                model_version=rec["model_version"],
            ).consume()


def collect_graph_stats(driver: Any, database: str = "neo4j") -> dict[str, Any]:
    """Query node counts per label and relationship counts per type."""
    with driver.session(database=database) as session:
        node_rows = session.run(
            "MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS count ORDER BY label"
        ).data()
        rel_rows = session.run(
            "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS count ORDER BY type"
        ).data()
        total_nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        total_rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]

    return {
        "total_nodes": total_nodes,
        "total_relationships": total_rels,
        "nodes_by_label": {r["label"]: r["count"] for r in node_rows},
        "relationships_by_type": {r["type"]: r["count"] for r in rel_rows},
    }


def _load_pub_metadata(db_path: Optional[str | Path]) -> dict[str, dict[str, Any]]:
    if not db_path or not Path(db_path).exists():
        return {}
    con = sqlite3.connect(db_path)
    try:
        rows = con.execute(
            "SELECT pmid, title, journal, pub_year, pub_types FROM raw_abstracts"
        ).fetchall()
        return {
            str(pmid): {
                "title": title or "",
                "journal": journal or "",
                "pub_year": pub_year,
                "pub_types": pub_types or "",
            }
            for pmid, title, journal, pub_year, pub_types in rows
        }
    finally:
        con.close()


def main() -> None:
    _load_dotenv()
    ap = argparse.ArgumentParser(description="Load validated assertions from JSONL into Neo4j.")
    ap.add_argument("--input", required=True, help="Extraction JSONL path")
    ap.add_argument("--aliases", default="data/aliases.yaml")
    ap.add_argument("--db", default="corpus.db", help="Optional SQLite DB for Publication metadata")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--clear", action="store_true", help="Clear Neo4j graph before loading")
    ap.add_argument("--no-ledger", action="store_true")
    args = ap.parse_args()

    password = os.environ.get("NEO4J_PASSWORD")
    if not password:
        raise SystemExit("NEO4J_PASSWORD environment variable is not set.")

    cfg = load_config(args.config) if Path(args.config).exists() else {}
    neo4j_cfg = cfg.get("neo4j", {})
    uri = neo4j_cfg.get("uri", "bolt://localhost:7687")
    user = neo4j_cfg.get("user", "neo4j")
    database = neo4j_cfg.get("database", "neo4j")

    index = load_aliases(args.aliases)
    pub_meta = _load_pub_metadata(args.db)
    valid_records, rejects = validate_and_prepare_records(args.input, index, pub_meta)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rejects_csv = out_dir / "load_rejects.csv"
    with open(rejects_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pmid", "reason", "raw_assertion"])
        w.writeheader()
        w.writerows(rejects)

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        load_records_to_neo4j(driver, valid_records, database=database, clear_first=args.clear)
        stats = collect_graph_stats(driver, database=database)
    finally:
        driver.close()

    stats["n_loaded_records"] = len(valid_records)
    stats["n_rejected_records"] = len(rejects)
    stats_json = out_dir / "graph_stats.json"
    with open(stats_json, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    if not args.no_ledger:
        cmd_str = "python " + " ".join(shlex.quote(a) for a in sys.argv)
        ledger_path = cfg.get("paths", {}).get("ledger_csv", "results/evidence_ledger.csv")
        append_ledger(
            claim_id="P1_graph_nodes",
            metric="total_nodes",
            value=stats["total_nodes"],
            n=len(valid_records),
            source_file=str(stats_json),
            command=cmd_str,
            ledger_path=ledger_path,
        )
        append_ledger(
            claim_id="P1_graph_rejects",
            metric="n_rejected_records",
            value=len(rejects),
            n=len(valid_records) + len(rejects),
            source_file=str(rejects_csv),
            command=cmd_str,
            ledger_path=ledger_path,
        )

    print(
        f"Loaded {len(valid_records)} assertions ({len(rejects)} rejected -> {rejects_csv}). "
        f"Graph: {stats['total_nodes']} nodes, {stats['total_relationships']} relationships."
    )


if __name__ == "__main__":
    main()
