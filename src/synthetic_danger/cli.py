"""Typer-based CLI for synthetic-danger."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

import typer

from synthetic_danger.uc1.runner import run_uc1  # type: ignore

class OutputFormat(str, Enum):
    text = "text"
    sarif = "sarif"


app = typer.Typer(help="Safety Compiler MVP (Trojan Horse Shell)")


@app.command()
def check(
    path: Path = typer.Argument(..., exists=False, readable=False, help="Path to analyze."),
    format: OutputFormat = typer.Option(
        OutputFormat.text,
        "--format",
        help="Output format.",
        case_sensitive=False,
    ),
) -> None:
    """Run a placeholder safety check."""
    if format == OutputFormat.sarif:
        typer.echo("{\"status\": \"safe\"}")
        return

    typer.echo(f"SAFE: {path}")


@app.command()
def uc1(
    change_set: Path = typer.Option(..., "--change-set", exists=False, help="Dir with before.json/after.json"),
    out: Path = typer.Option(Path("demo_outputs"), "--out", help="Output directory"),
    seed: int = typer.Option(1234, "--seed", help="Random seed"),
    format: str = typer.Option("html", "--format", help="Report format: html or xlsx"),
) -> None:
    """Generate UC-1 Design Change Review package."""
    run_uc1(str(change_set), str(out), int(seed), str(format))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
