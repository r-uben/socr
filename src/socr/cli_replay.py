"""``replay``, ``cascade-replay`` and ``judge-benchmark`` subcommands.

Moved verbatim out of ``socr.cli``, which re-exports them. Imported at the bottom of
``socr.cli`` after the ``cli`` group is bound.
"""

from pathlib import Path

import click

from socr.cli import cli, console


@cli.command()  # type: ignore[has-type]  # mypy cannot type decorators across the cli import cycle
@click.argument("manifest_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path),
    help="Blob cache directory (default: <manifest dir>/cache)",
)
@click.option(
    "-o", "--output", type=click.Path(path_type=Path), help="Write markdown here (default: stdout)"
)
def replay(manifest_path: Path, cache_dir: Path | None, output: Path | None) -> None:
    """Rebuild a document from a manifest + cache — NO engine calls.

    Reproducible reconstruction for a citable corpus: given the manifest written
    by an earlier run and the content-addressed blob cache, reassemble the exact
    markdown without invoking any OCR engine or model. Safe to run headless/HPC.
    """
    from socr.core.cache import BlobStore
    from socr.core.manifest import Manifest, copy_page_assets, stale_assets, stale_pages
    from socr.core.manifest import replay as do_replay

    cache_dir = cache_dir or manifest_path.parent / "cache"
    manifest = Manifest.load(manifest_path)
    store = BlobStore(cache_dir)
    # Visual assets (figures/charts/equation crops) live alongside the manifest
    # itself, not in the text BlobStore -- their logical_path is relative to
    # manifest.json's own directory (see build_manifest's `doc_dir`).
    source_dir = manifest_path.resolve().parent

    missing = stale_pages(manifest, store)
    if missing:
        raise click.ClickException(
            f"cache at {cache_dir} is missing blobs for pages {missing}; "
            f"re-run `socr agent` to regenerate them."
        )

    # GH-170: a page blob can be intact while the figure/chart/equation PNG it
    # links to is gone, corrupted, or was never verified because it predates
    # asset provenance. Fail explicitly here -- BEFORE reassembling the
    # markdown -- rather than silently shipping a document with broken links.
    asset_issues = stale_assets(manifest, source_dir)
    if asset_issues:
        by_kind: dict[str, list[str]] = {"missing": [], "modified": []}
        for issue in asset_issues:
            by_kind.setdefault(issue.kind, []).append(
                f"page {issue.page_num}: {issue.logical_path} ({issue.detail})"
            )
        parts = [
            f"{kind} ({len(items)}): " + "; ".join(items)
            for kind, items in by_kind.items()
            if items
        ]
        raise click.ClickException(
            f"cache at {source_dir} has {len(asset_issues)} broken visual asset(s) -- "
            + " | ".join(parts)
            + "; re-run `socr agent` to regenerate them."
        )

    markdown = do_replay(manifest, store)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(markdown, encoding="utf-8")
        # GH-170 acceptance #3: replaying to a directory other than the
        # manifest's own must not ship relative image links pointing at
        # nothing there. Copy the (already-verified) assets alongside it.
        copied = copy_page_assets(manifest, source_dir, output.parent)
        asset_note = f", {len(copied)} asset(s) copied" if copied else ""
        console.print(
            f"[green]Replayed[/green] {manifest.pdf_filename} "
            f"({manifest.page_count} pages) -> {output} [dim](0 model calls{asset_note})[/dim]"
        )
    else:
        click.echo(markdown)


@cli.command("cascade-replay")  # type: ignore[has-type]  # mypy cannot type decorators across the cli import cycle
@click.argument("paths", nargs=-1, type=click.Path(path_type=Path, exists=True))
@click.option(
    "--audit-min-words",
    default=40,
    show_default=True,
    help="Word-count threshold used for sparse-page exemption in NEW rules",
)
@click.option(
    "--stratified-out",
    type=click.Path(path_type=Path),
    default=None,
    help="Write stratified page list (JSON) for capped paid Gemini comparison",
)
@click.option(
    "--comparison-limit",
    default=200,
    show_default=True,
    help="Max pages in --stratified-out",
)
@click.option(
    "--pdf-root",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    default=None,
    help="Source PDF directory for stratified comparison lists",
)
@click.option(
    "--stratified-seed",
    default=0,
    show_default=True,
    help="RNG seed for stratified page selection",
)
@click.option(
    "--max-pages-per-doc",
    default=4,
    show_default=True,
    help="Cap stratified picks per manifest",
)
def cascade_replay(
    paths: tuple[Path, ...],
    audit_min_words: int,
    stratified_out: Path | None,
    comparison_limit: int,
    pdf_root: Path | None,
    stratified_seed: int,
    max_pages_per_doc: int,
) -> None:
    """Project Gemini usage from recorded manifests under old vs new routing rules.

    Reads ``manifest.json`` files only — no OCR engine calls.
    """
    import json

    from socr.routing.cascade_replay import (
        ReplayRules,
        replay_paths,
        select_stratified_comparison_pages,
    )

    manifest_paths: list[Path] = []
    for p in paths:
        if p.is_file() and p.name == "manifest.json":
            manifest_paths.append(p)
        elif p.is_dir():
            manifest_paths.extend(sorted(p.rglob("manifest.json")))
    if not manifest_paths:
        raise click.ClickException("no manifest.json files found in the given paths")
    rules = ReplayRules(audit_min_words=audit_min_words)
    summary = replay_paths(manifest_paths, rules=rules)
    if stratified_out is not None:
        stratified = select_stratified_comparison_pages(
            manifest_paths,
            rules=rules,
            limit=comparison_limit,
            pdf_root=pdf_root,
            seed=stratified_seed,
            max_pages_per_doc=max_pages_per_doc,
        )
        summary["stratified_comparison"] = {
            "comparison_limit": stratified["comparison_limit"],
            "max_pages_per_doc": stratified["max_pages_per_doc"],
            "selection_seed": stratified["selection_seed"],
            "pool_size": stratified["pool_size"],
            "selected_count": stratified["selected_count"],
            "selected_manifest_count": stratified["selected_manifest_count"],
            "stratum_counts_in_pool": stratified["stratum_counts_in_pool"],
            "gemini_block_reasons": stratified["gemini_block_reasons"],
        }
        stratified_out.parent.mkdir(parents=True, exist_ok=True)
        stratified_out.write_text(json.dumps(stratified, indent=2), encoding="utf-8")
    click.echo(json.dumps(summary, indent=2))


@cli.command("judge-benchmark")  # type: ignore[has-type]  # mypy cannot type decorators across the cli import cycle
@click.argument("dataset_dir", type=click.Path(exists=True, path_type=Path))
@click.option("--model", default="qwen3.8:27b", help="Ollama vision model for the judge")
@click.option("--host", default="http://localhost:11434", help="Ollama host")
def judge_benchmark(dataset_dir: Path, model: str, host: str) -> None:
    """Measure the OCR-faithfulness judge against a labeled page set.

    DATASET_DIR must contain labels.json + referenced images/ and ocr/ files
    (see socr.judge.benchmark). Reports the two error rates that matter: false
    negatives (mangled pages let through -> corpus poisoning) and false positives
    (good pages flagged -> wasted re-OCR budget).
    """
    from socr.judge.benchmark import load_dataset, run_benchmark
    from socr.judge.ollama_judge import OllamaVisionJudge

    judge = OllamaVisionJudge(model=model, host=host)
    if not judge.is_available():
        raise click.ClickException(
            f"Ollama model {model!r} not available at {host}. "
            f"Pull it (`ollama pull {model}`) or pass --model/--host."
        )
    dataset = load_dataset(dataset_dir)
    if not dataset:
        raise click.ClickException(f"no labeled pages found in {dataset_dir}")

    console.print(f"[dim]Judging {len(dataset)} pages with {model}...[/dim]")
    report = run_benchmark(judge, dataset)
    console.print("\n[bold]Judge benchmark[/bold]")
    console.print(report.summary())
