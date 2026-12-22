"""Rich CLI for Research Agent v2 (ask, deep, serve, doctor)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any, Literal

import uvicorn
from rich.console import Console
from rich.table import Table

from src.config import Settings, get_settings
from src.engine import ResearchEngine
from src.extractor import PageExtractor
from src.llm import LLMClient
from src.search import SearchOrchestrator
from src.storage import ThreadStore

console = Console()


async def run_doctor(settings: Settings | None = None, *, quiet: bool = False) -> dict[str, Any]:
    """Check Groq key, local Ollama/OpenAI models, search providers, and storage."""
    cfg = settings or get_settings()
    llm = LLMClient(cfg)
    info = await llm.check_providers()

    if not quiet:
        table = Table(title="Research Agent Doctor", show_header=True)
        table.add_column("Component", style="bold")
        table.add_column("Status")
        table.add_column("Details")

        groq = info["groq"]
        table.add_row(
            "Groq Cloud",
            "[green]Ready[/green]" if groq["available"] else "[yellow]No API Key[/yellow]",
            f"smart={groq['default_model']}, fast={groq['fast_model']}",
        )

        local = info["local"]
        local_models = ", ".join(local["models"][:5]) if local["models"] else "none detected"
        table.add_row(
            "Local AI",
            "[green]Ready[/green]" if local["available"] else "[yellow]Offline[/yellow]",
            f"{local['base_url']} ({local_models})",
        )

        table.add_row(
            "Default Provider",
            f"[cyan]{info['default_provider']}[/cyan]",
            f"LLM_PROVIDER={cfg.llm_provider}",
        )
        table.add_row(
            "Search Providers",
            "[green]Active[/green]",
            ", ".join(info["search_providers"]),
        )
        table.add_row("SQLite DB", "[green]Configured[/green]", str(cfg.db_path))
        console.print(table)

    return info


async def _run_query(
    query: str,
    *,
    mode: Literal["quick", "deep"],
    provider: str | None,
    model: str | None,
) -> int:
    cfg = get_settings()
    llm = LLMClient(cfg)
    search = SearchOrchestrator(cfg)
    extractor = PageExtractor()
    store = ThreadStore(cfg.db_path)
    engine = ResearchEngine(cfg, llm, search, extractor, store)

    thread = store.create_thread(title=query[:90])
    sources: list[dict[str, Any]] = []
    followups: list[str] = []
    metrics: dict[str, Any] = {}
    report_filename: str | None = None

    started_stream = False
    completed = False
    try:
        async for ev in engine.run(
            thread["id"],
            query,
            mode=mode,
            provider=provider,
            model=model,
        ):
            if ev.event == "stage" and not started_stream:
                console.print(f"[dim]• {ev.data.get('detail', '')}[/dim]")
            elif ev.event == "sources":
                sources = ev.data.get("sources", [])
            elif ev.event == "token":
                if not started_stream:
                    console.print()
                    started_stream = True
                console.print(ev.data.get("text", ""), end="", markup=False, highlight=False)
            elif ev.event == "followups":
                followups = ev.data.get("questions", [])
            elif ev.event == "metrics":
                metrics = ev.data
            elif ev.event == "done":
                report_filename = ev.data.get("report_filename")
                completed = True
            elif ev.event == "error":
                console.print(f"\n[red]Error:[/red] {ev.data.get('message')}")
                return 1
    except Exception as exc:  # noqa: BLE001
        console.print(f"\n[red]Error:[/red] {exc}")
        return 1
    finally:
        if not completed:
            saved = store.get_thread(thread["id"])
            if saved is not None and not saved["turns"]:
                store.delete_thread(thread["id"])

    console.print("\n")
    if sources:
        console.print("[bold]Sources[/bold]")
        for src in sources:
            console.print(f"  [{src['idx']}] {src['title']} — [dim]{src['url']}[/dim]")
        console.print()

    if followups:
        console.print("[bold]Follow-ups[/bold]")
        for q in followups:
            console.print(f"  • {q}")
        console.print()

    if metrics:
        console.print(
            f"[dim]{metrics.get('provider')} · {metrics.get('model')} · "
            f"{metrics.get('tokens_per_second', 0)} tok/s · "
            f"{metrics.get('source_count', 0)} sources · "
            f"{metrics.get('duration_ms', 0) / 1000:.1f}s[/dim]"
        )
    if report_filename:
        console.print(f"[green]Saved Deep Report:[/green] outputs/{report_filename}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="research-agent",
        description="Perplexity-grade research CLI & web workbench (Groq + Local AI).",
    )
    sub = parser.add_subparsers(dest="command")

    for cmd_name, help_text in (
        ("ask", "Fast interactive web-grounded Q&A"),
        ("deep", "Multi-round Deep Research report with APA references"),
    ):
        p = sub.add_parser(cmd_name, help=help_text)
        p.add_argument("query", nargs="+", help="Question or research topic")
        p.add_argument("--provider", choices=["auto", "groq", "local"], default=None)
        p.add_argument("--model", default=None, help="Explicit model override")

    serve_p = sub.add_parser("serve", help="Start the FastAPI + React research workbench")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=None)
    serve_p.add_argument("--reload", action="store_true")

    sub.add_parser("doctor", help="Verify Groq, Local AI (Ollama), and search backends")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "doctor":
        asyncio.run(run_doctor())
        return 0

    if args.command == "serve":
        cfg = get_settings()
        port = args.port or cfg.port
        console.print(f"Starting Research Agent at [bold]http://{args.host}:{port}[/bold]")
        uvicorn.run("src.server:app", host=args.host, port=port, reload=args.reload)
        return 0

    if args.command in ("ask", "deep"):
        query_str = " ".join(args.query).strip()
        mode: Literal["quick", "deep"] = "deep" if args.command == "deep" else "quick"
        return asyncio.run(
            _run_query(query_str, mode=mode, provider=args.provider, model=args.model)
        )

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
