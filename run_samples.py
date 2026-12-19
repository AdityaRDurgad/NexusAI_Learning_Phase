"""Run a handful of sample queries and write the outputs to sample_outputs.md.

Takes one real question of each MultiHop-RAG type (inference, comparison, temporal, null)
plus any extra questions you pass with -q. Paste the resulting file into the README.

    python run_samples.py
    python run_samples.py -q "Find the connection between Company A and Company B"
"""
import argparse
import json
import random

from investigator import config
from investigator.agent import build_agent, investigate
from investigator.ingest import download_queries
from investigator.tools import references_for


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--query", action="append", default=[], help="extra custom question")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    download_queries()
    data = json.loads(config.QUERIES_PATH.read_text(encoding="utf-8"))
    rng = random.Random(args.seed)
    picks = []
    for qtype in ("inference_query", "comparison_query", "temporal_query", "null_query"):
        pool = [d for d in data if d["question_type"] == qtype]
        if pool:
            picks.append(rng.choice(pool))

    agent = build_agent()
    out = ["# Sample queries and outputs\n"]
    items = [(p["query"], p["question_type"], p["answer"]) for p in picks]
    items += [(q, "custom", None) for q in args.query]
    for n, (q, qtype, gold) in enumerate(items, 1):
        print(f"[{n}/{len(items)}] {q}")
        res = investigate(q, agent)
        known, _ = references_for(res["answer"])
        out.append(f"## {n}. {qtype}\n\n**Question:** {q}\n")
        out.append("**Tool calls:**\n")
        out += [f"- `{s['tool']}({', '.join(f'{k}={v!r}' for k, v in s['args'].items())})`" for s in res["steps"]]
        out.append(f"\n**Agent answer:**\n\n{res['answer']}\n")
        if gold is not None:
            out.append(f"**Dataset ground truth:** {gold}\n")
        if known:
            out.append("**References:**\n")
            out += [f"- [{r['id']}] {r['title']} - {r['source']}, {r['published_at']} - {r['url']}" for r in known]
        out.append("\n---\n")
    open("sample_outputs.md", "w", encoding="utf-8").write("\n".join(out))
    print("Wrote sample_outputs.md")


if __name__ == "__main__":
    main()
