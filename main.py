"""Command-line interface for the AI Investigation Agent.

    python main.py                       # interactive
    python main.py -q "Is there any connection between X and Y?"
    python main.py -q "..." --quiet      # only show the final answer
"""
import argparse

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from investigator.agent import build_agent, investigate
from investigator.tools import references_for

console = Console()


def show_step(kind: str, text: str) -> None:
    if kind == "call":
        console.print(f"[bold cyan]> TOOL CALL[/] {text}")
    elif kind == "result":
        preview = text if len(text) < 500 else text[:500] + " ..."
        console.print(f"[dim]{preview}[/]\n")


def run(question: str, agent, quiet: bool) -> None:
    console.print(Panel(question, title="Question", border_style="yellow"))
    result = investigate(question, agent, on_step=None if quiet else show_step)
    console.print(Panel(result["answer"], title="Answer", border_style="green"))

    known, unknown = references_for(result["answer"])
    if known:
        table = Table(title="References", show_lines=True)
        for col in ("ID", "Title", "Source", "Date", "URL"):
            table.add_column(col, overflow="fold")
        for r in known:
            table.add_row(r["id"], r["title"], r["source"], r["published_at"], r["url"])
        console.print(table)
    if unknown:
        console.print(f"[bold red]Warning:[/] answer cites unknown ids {unknown} (possible hallucination)")
    console.print(f"[dim]{result['tool_calls']} tool call(s) used[/]\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="AI Investigation Agent")
    ap.add_argument("-q", "--query", help="ask one question and exit")
    ap.add_argument("--quiet", action="store_true", help="hide the tool-call trace")
    args = ap.parse_args()

    agent = build_agent()
    if args.query:
        run(args.query, agent, args.quiet)
        return
    console.print("[bold]AI Investigation Agent[/] - type a question, or 'exit' to quit.")
    while True:
        try:
            q = console.input("[bold yellow]?[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit", ""}:
            break
        run(q, agent, args.quiet)


if __name__ == "__main__":
    main()
