#!/usr/bin/env python3
"""
NeuroImmunoGraph - Step 1: PubMed ingestion.

Fetches abstracts via NCBI E-utilities (ESearch + EFetch), parses the XML,
and stores them in SQLite. Re-running is safe: existing PMIDs are skipped.
Every run is logged (query, date window, counts) so the corpus is reproducible.

Usage:
  python ingest_pubmed.py --email you@example.com --api-key YOUR_KEY \
      --mindate 2010/01/01 --maxdate 2026/12/31 --max-records 3000 --db corpus.db

  python ingest_pubmed.py --email you@example.com --count-only     # just report the hit count
"""
import argparse
import datetime as dt
import os
import sqlite3
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests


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

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# DRAFT query - tune after looking at --count-only results and a sample of hits.
DEFAULT_QUERY = (
    '("multiple sclerosis"[MeSH Terms] OR "neuromyelitis optica"[MeSH Terms]) '
    'AND ("cerebrospinal fluid"[MeSH Terms] OR serum OR plasma) '
    'AND (cytokine*[tiab] OR interleukin*[tiab] OR chemokine*[tiab] OR '
    'neurofilament*[tiab] OR GFAP[tiab] OR AQP4[tiab]) '
    'AND hasabstract AND English[lang]'
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_abstracts (
    pmid          TEXT PRIMARY KEY,
    title         TEXT,
    abstract_text TEXT,
    journal       TEXT,
    pub_year      INTEGER,
    pub_types     TEXT,      -- '|' separated
    mesh_terms    TEXT,      -- '|' separated
    doi           TEXT,
    language      TEXT,
    fetched_at    TEXT,
    processed_flag INTEGER DEFAULT 0,
    split         TEXT       -- later: 'dev' or 'test' (assigned once, never changed)
);
CREATE TABLE IF NOT EXISTS ingest_runs (
    run_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at     TEXT,
    query      TEXT,
    mindate    TEXT,
    maxdate    TEXT,
    n_found    INTEGER,
    n_fetched  INTEGER,
    n_new      INTEGER
);
"""


class Client:
    def __init__(self, email, api_key=None):
        self.email, self.api_key = email, api_key
        self.delay = 0.11 if api_key else 0.35  # NCBI: 10 req/s with key, 3 without
        self.session = requests.Session()

    def _params(self, extra):
        p = {"tool": "neuroimmunograph", "email": self.email, **extra}
        if self.api_key:
            p["api_key"] = self.api_key
        return p

    def _request(self, method, endpoint, params, retries=5):
        url = f"{EUTILS}/{endpoint}"
        for attempt in range(retries):
            time.sleep(self.delay)
            try:
                if method == "POST":
                    r = self.session.post(url, data=self._params(params), timeout=60)
                else:
                    r = self.session.get(url, params=self._params(params), timeout=60)
                if r.status_code == 200:
                    return r
                print(f"  HTTP {r.status_code}, retrying ({attempt + 1}/{retries})", file=sys.stderr)
            except requests.RequestException as e:
                print(f"  network error: {e}, retrying ({attempt + 1}/{retries})", file=sys.stderr)
            time.sleep(2 ** attempt)
        raise RuntimeError(f"E-utilities request failed: {endpoint}")

    def esearch(self, query, mindate, maxdate, max_records):
        """Return (total_count, [pmids]) for the query, up to max_records."""
        base = {"db": "pubmed", "term": query, "retmode": "json",
                "datetype": "pdat", "mindate": mindate, "maxdate": maxdate}
        first = self._request("GET", "esearch.fcgi", {**base, "retmax": 0}).json()["esearchresult"]
        total = int(first["count"])
        pmids, page = [], 2000
        for start in range(0, min(total, max_records), page):
            n = min(page, max_records - start)
            res = self._request("GET", "esearch.fcgi",
                                {**base, "retstart": start, "retmax": n, "sort": "pub_date"}).json()
            pmids.extend(res["esearchresult"]["idlist"])
        return total, pmids

    def efetch_xml(self, pmids):
        r = self._request("POST", "efetch.fcgi",
                          {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"})
        return r.text


def _text(elem):
    """Full text of an element including inline markup like <i> or <sub>."""
    return "".join(elem.itertext()).strip() if elem is not None else ""


def parse_articles(xml_text):
    """Parse PubMed EFetch XML into a list of dicts. Skips records with no abstract."""
    root = ET.fromstring(xml_text)
    out = []
    for art in root.findall(".//PubmedArticle"):
        pmid = _text(art.find("./MedlineCitation/PMID"))
        title = _text(art.find("./MedlineCitation/Article/ArticleTitle"))

        parts = []
        for ab in art.findall("./MedlineCitation/Article/Abstract/AbstractText"):
            label = ab.get("Label")
            body = _text(ab)
            if body:
                parts.append(f"{label}: {body}" if label else body)
        abstract = "\n".join(parts)
        if not abstract:
            continue  # no abstract -> unusable for this project

        year = None
        y = art.find("./MedlineCitation/Article/Journal/JournalIssue/PubDate/Year")
        if y is not None and y.text:
            year = int(y.text)
        else:
            md = _text(art.find("./MedlineCitation/Article/Journal/JournalIssue/PubDate/MedlineDate"))
            if md[:4].isdigit():
                year = int(md[:4])
            else:
                ay = art.find("./MedlineCitation/Article/ArticleDate/Year")
                if ay is not None and ay.text:
                    year = int(ay.text)

        doi = ""
        for aid in art.findall("./PubmedData/ArticleIdList/ArticleId"):
            if aid.get("IdType") == "doi":
                doi = _text(aid)

        out.append({
            "pmid": pmid,
            "title": title,
            "abstract_text": abstract,
            "journal": _text(art.find("./MedlineCitation/Article/Journal/Title")),
            "pub_year": year,
            "pub_types": "|".join(_text(p) for p in art.findall(
                "./MedlineCitation/Article/PublicationTypeList/PublicationType")),
            "mesh_terms": "|".join(_text(m) for m in art.findall(
                "./MedlineCitation/MeshHeadingList/MeshHeading/DescriptorName")),
            "doi": doi,
            "language": _text(art.find("./MedlineCitation/Article/Language")),
        })
    return out


def main():
    _load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--email", required=True, help="required by NCBI usage policy")
    ap.add_argument("--api-key", default=os.environ.get("NCBI_API_KEY"))
    ap.add_argument("--query", default=DEFAULT_QUERY)
    ap.add_argument("--mindate", default="2010/01/01")
    ap.add_argument("--maxdate", default=dt.date.today().strftime("%Y/%m/%d"))
    ap.add_argument("--max-records", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--db", default="corpus.db")
    ap.add_argument("--count-only", action="store_true")
    a = ap.parse_args()

    client = Client(a.email, a.api_key)
    total, pmids = client.esearch(a.query, a.mindate, a.maxdate,
                                  0 if a.count_only else a.max_records)
    print(f"PubMed reports {total} matching records for this query and window.")
    if a.count_only:
        return

    con = sqlite3.connect(a.db)
    con.executescript(SCHEMA)
    existing = {r[0] for r in con.execute("SELECT pmid FROM raw_abstracts")}
    todo = [p for p in dict.fromkeys(pmids) if p not in existing]  # dedupe, keep order
    print(f"{len(pmids)} PMIDs retrieved, {len(todo)} not yet in {a.db}.")

    fetched = new = 0
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    for i in range(0, len(todo), a.batch):
        chunk = todo[i:i + a.batch]
        records = parse_articles(client.efetch_xml(chunk))
        fetched += len(chunk)
        for rec in records:
            cur = con.execute(
                "INSERT OR IGNORE INTO raw_abstracts "
                "(pmid,title,abstract_text,journal,pub_year,pub_types,mesh_terms,doi,language,fetched_at) "
                "VALUES (:pmid,:title,:abstract_text,:journal,:pub_year,:pub_types,:mesh_terms,:doi,:language,:fetched_at)",
                {**rec, "fetched_at": now})
            new += cur.rowcount
        con.commit()
        print(f"  fetched {fetched}/{len(todo)}  (stored {new} with abstracts)")

    con.execute("INSERT INTO ingest_runs (run_at,query,mindate,maxdate,n_found,n_fetched,n_new) "
                "VALUES (?,?,?,?,?,?,?)", (now, a.query, a.mindate, a.maxdate, total, fetched, new))
    con.commit()
    n = con.execute("SELECT COUNT(*) FROM raw_abstracts").fetchone()[0]
    print(f"Done. {new} new abstracts. Corpus size: {n}.")


if __name__ == "__main__":
    main()
