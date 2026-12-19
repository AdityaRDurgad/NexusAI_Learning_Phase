"""Small benchmark of the agent on MultiHop-RAG questions.

For each sampled question it checks
  * answer correctness - gold answer appears in the agent's answer (null queries: the agent says
    the information is insufficient), and
  * evidence recall - fraction of gold evidence articles (matched by URL) that the agent cited.

    python evaluate.py --n 20
    python evaluate.py --n 40 --type comparison_query
"""
import argparse
import json
import random
import re
from collections import defaultdict

from investigator import config
from investigator.agent import build_agent, investigate
from investigator.ingest import download_queries
from investigator.tools import docs_store, references_for


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def is_correct(gold: str, pred: str, qtype: str) -> bool:
    if qtype == "null_query":
        return bool(re.search(r"insufficient|not enough|cannot be (answered|determined)|no information", pred, re.I))
    g, p = norm(gold), norm(pred)
    if g in {"yes", "no"}:
        m = re.search(r"\*\*answer:\*\*\s*(yes|no)", pred, re.I) or re.search(r"\b(yes|no)\b", pred, re.I)
        return bool(m) and m.group(1).lower() == g
    return g in p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--type", default=None, help="inference_query | comparison_query | temporal_query | null_query")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    download_queries()
    data = json.loads(config.QUERIES_PATH.read_text(encoding="utf-8"))
    n_docs = len(docs_store())
    url_to_id = {d["url"]: i for i, d in docs_store().items()}
    data = [d for d in data if not args.type or d["question_type"] == args.type]
    random.Random(args.seed).shuffle(data)
    sample = data[: args.n]

    agent = build_agent()
    stats = defaultdict(lambda: {"n": 0, "correct": 0, "recall": 0.0, "tools": 0})
    log = []
    for i, item in enumerate(sample, 1):
        qtype = item["question_type"]
        res = investigate(item["query"], agent)
        ok = is_correct(item["answer"], res["answer"], qtype)
        cited = {r["id"] for r in references_for(res["answer"])[0]}
        gold_ids = {url_to_id[e["url"]] for e in item.get("evidence_list", []) if e.get("url") in url_to_id}
        recall = len(cited & gold_ids) / len(gold_ids) if gold_ids else float("nan")
        s = stats[qtype]
        s["n"] += 1
        s["correct"] += ok
        s["tools"] += res["tool_calls"]
        s["recall"] += 0 if recall != recall else recall
        log.append({"query": item["query"], "gold": item["answer"], "pred": res["answer"],
                    "correct": ok, "evidence_recall": recall, "tool_calls": res["tool_calls"]})
        print(f"[{i}/{len(sample)}] {qtype:17s} correct={ok} recall={recall:.2f} tools={res['tool_calls']}")

    print(f"\n(index covers {n_docs} articles)")
    print(f"{'type':18s} {'n':>3s} {'accuracy':>9s} {'ev.recall':>10s} {'avg tools':>10s}")
    for t, s in stats.items():
        print(f"{t:18s} {s['n']:3d} {s['correct']/s['n']:9.2f} {s['recall']/s['n']:10.2f} {s['tools']/s['n']:10.1f}")
    json.dump(log, open("eval_results.json", "w"), indent=2)
    print("Details saved to eval_results.json")


if __name__ == "__main__":
    main()
