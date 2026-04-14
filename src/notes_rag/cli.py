"""Typer CLI for notes-rag."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from .chat import DEFAULT_BASE_URL, DEFAULT_MODEL, ask as ask_llm
from .embedder import DEFAULT_MODEL as DEFAULT_EMBED_MODEL
from .index_store import DEFAULT_INDEX_DIR, IndexStore
from .indexer import build_index
from .searcher import search

app = typer.Typer(help="Local RAG over a markdown notes directory.")
console = Console()


@app.command()
def index(
    notes_dir: Path = typer.Argument(..., help="Directory containing markdown notes."),
    index_dir: Path = typer.Option(DEFAULT_INDEX_DIR, "--index", "-i", help="Where to store the index."),
    model: str = typer.Option(DEFAULT_EMBED_MODEL, "--model", "-m", help="Embedding model name."),
    rebuild: bool = typer.Option(False, "--rebuild", help="Wipe existing index first."),
) -> None:
    """Build (or update) the embedding index from a notes directory."""
    if not notes_dir.is_dir():
        console.print(f"[red]{notes_dir} is not a directory.[/red]")
        raise typer.Exit(code=1)
    console.print(f"[bold]Indexing[/bold] {notes_dir} → {index_dir}  (model: {model})")
    stats = build_index(notes_dir, index_dir=index_dir, model_name=model, rebuild=rebuild)
    console.print(f"[green]✓[/green] {stats['files']} files → {stats['chunks']} chunks indexed.")


@app.command(name="search")
def search_cmd(
    query: str = typer.Argument(..., help="Search query."),
    index_dir: Path = typer.Option(DEFAULT_INDEX_DIR, "--index", "-i"),
    top_k: int = typer.Option(5, "--top", "-k"),
) -> None:
    """Show top-k matching chunks for a query."""
    store = IndexStore(index_dir=index_dir)
    hits = search(store, query, top_k=top_k)
    if not hits:
        console.print("[yellow]No matches (is the index empty?).[/yellow]")
        return
    for i, h in enumerate(hits, start=1):
        title = f"#{i}  score={h.score:.3f}  · {h.chunk.source} · {h.chunk.heading}"
        console.print(Panel(Markdown(h.chunk.text), title=title, border_style="cyan"))


@app.command()
def ask(
    question: str = typer.Argument(...),
    index_dir: Path = typer.Option(DEFAULT_INDEX_DIR, "--index", "-i"),
    top_k: int = typer.Option(5, "--top", "-k"),
    base_url: str = typer.Option(DEFAULT_BASE_URL, "--base-url", "-u"),
    model: str = typer.Option(DEFAULT_MODEL, "--model", "-m"),
) -> None:
    """Retrieve top-k chunks and ask the local LLM to answer."""
    store = IndexStore(index_dir=index_dir)
    hits = search(store, question, top_k=top_k)
    if not hits:
        console.print("[yellow]No matches in index.[/yellow]")
        raise typer.Exit(code=1)

    console.print(f"[dim]Retrieved {len(hits)} chunks.[/dim]")
    try:
        answer = ask_llm(question, hits, base_url=base_url, model=model)
    except Exception as exc:
        console.print(f"[red]LLM call failed: {exc}[/red]")
        console.print("[yellow]Showing retrieved chunks instead:[/yellow]")
        for i, h in enumerate(hits, start=1):
            console.print(Panel(h.chunk.text[:400], title=f"#{i} {h.chunk.source}"))
        raise typer.Exit(code=1)

    console.print(Panel(Markdown(answer), title="Answer", border_style="green"))


@app.command()
def status(index_dir: Path = typer.Option(DEFAULT_INDEX_DIR, "--index", "-i")) -> None:
    """Show index stats."""
    store = IndexStore(index_dir=index_dir)
    console.print(f"Index dir: {store.index_dir}")
    console.print(f"Chunks:    {store.count()}")
    console.print(f"Model:     {store.get_meta('model') or '—'}")
    console.print(f"Notes dir: {store.get_meta('notes_dir') or '—'}")


@app.command()
def version() -> None:
    from . import __version__
    console.print(f"notes-rag {__version__}")


if __name__ == "__main__":
    app()
