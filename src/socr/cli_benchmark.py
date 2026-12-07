"""``benchmark init``, ``binding-coverage`` and ``calibrate`` subcommands.

Moved verbatim out of ``socr.cli``, which re-exports them. ``benchmark run`` and
``benchmark score`` stay in ``socr.cli`` because they call its private
``_print_results_summary`` helper.
"""

from pathlib import Path

import click

from socr.cli import benchmark, console
from socr.core.config import PipelineConfig


@benchmark.command("init")  # type: ignore[has-type]  # mypy cannot type decorators across the cli import cycle
@click.option(
    "--papers-dir",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Directory containing benchmark PDFs (default: Papers library)",
)
@click.option(
    "-o",
    "--output-dir",
    type=click.Path(path_type=Path),
    default=Path("benchmark"),
    help="Output directory for benchmark data (default: ./benchmark)",
)
def benchmark_init(papers_dir: Path | None, output_dir: Path) -> None:
    """Create benchmark set, extract ground truth, and generate scanned PDFs.

    Resolves the 10 benchmark papers from the Papers library, extracts
    native text as ground truth, and creates 2 synthetic scanned PDFs.
    """
    from socr.benchmark.dataset import BenchmarkPaper, build_benchmark_set
    from socr.benchmark.ground_truth import GroundTruthExtractor
    from socr.benchmark.rasterize import RASTERIZE_SPECS, PaperRasterizer

    output_dir = Path(output_dir)

    # 1. Build benchmark set
    console.print("[bold]Building benchmark set...[/bold]")
    try:
        bench = build_benchmark_set(papers_dir)
    except FileNotFoundError as e:
        raise click.ClickException(str(e))

    console.print(f"  Found {len(bench.papers)} papers")
    for cat, papers in sorted(bench.by_category().items()):
        console.print(f"    {cat}: {len(papers)} papers")

    # 2. Extract ground truth
    console.print("\n[bold]Extracting ground truth...[/bold]")
    extractor = GroundTruthExtractor()
    gt_dir = output_dir / "ground_truth"

    for paper in bench.papers:
        paper_gt_dir = gt_dir / paper.name
        console.print(f"  {paper.name} ({paper.page_count}p)...", end=" ")
        truths = extractor.extract_and_save(paper.pdf_path, paper_gt_dir)
        paper.ground_truth_path = paper_gt_dir
        total_words = sum(t.word_count for t in truths)
        console.print(f"[green]{total_words} words[/green]")

    # 3. Rasterize synthetic scanned PDFs
    console.print("\n[bold]Creating synthetic scanned PDFs...[/bold]")
    rasterizer = PaperRasterizer()
    scanned_dir = output_dir / "scanned"
    paper_by_name = {p.name: p for p in bench.papers}

    for spec in RASTERIZE_SPECS:
        source_paper = paper_by_name.get(spec["source_name"])
        if not source_paper:
            console.print(f"  [yellow]Skipping {spec['source_name']}: not found[/yellow]")
            continue

        out_path = scanned_dir / f"{spec['output_name']}.pdf"
        console.print(f"  {spec['output_name']} @ {spec['dpi']} DPI...", end=" ")
        rasterizer.rasterize(source_paper.pdf_path, out_path, dpi=spec["dpi"])

        # Add scanned version to benchmark set
        scanned_paper = BenchmarkPaper(
            name=spec["output_name"],
            pdf_path=out_path,
            category="scanned",
            page_count=source_paper.page_count,
            ground_truth_path=source_paper.ground_truth_path,
            notes=spec["notes"],
        )
        bench.papers.append(scanned_paper)
        console.print("[green]done[/green]")

    # 4. Save benchmark set manifest
    manifest_path = output_dir / "benchmark.json"
    bench.save(manifest_path)
    console.print(f"\n[bold green]Benchmark set saved:[/bold green] {manifest_path}")
    console.print(f"  {len(bench.papers)} papers ({len(RASTERIZE_SPECS)} scanned)")


@benchmark.command("binding-coverage")  # type: ignore[has-type]  # mypy cannot type decorators across the cli import cycle
@click.option(
    "--manifest",
    "manifest_path",
    type=click.Path(path_type=Path),
    required=True,
    help="Content-free self-bind coverage manifest",
)
@click.option(
    "--pdf-root",
    type=click.Path(path_type=Path),
    required=True,
    help="Directory containing PDFs referenced by the manifest",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["json", "summary"]),
    default="json",
    show_default=True,
    help="Output format",
)
def benchmark_binding_coverage(manifest_path: Path, pdf_root: Path, output_format: str) -> None:
    """Measure native self-binding coverage without emitting document content."""
    from socr.benchmark.binding_coverage import measure_manifest, summary_text

    if not manifest_path.exists() or not manifest_path.is_file():
        raise click.ClickException(f"manifest is not a file: {manifest_path}")
    if not pdf_root.exists() or not pdf_root.is_dir():
        raise click.ClickException(f"PDF root is not a directory: {pdf_root}")

    try:
        report = measure_manifest(manifest_path, pdf_root)
    except (FileNotFoundError, OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    if output_format == "json":
        click.echo(report.to_json(), nl=False)
    else:
        click.echo(summary_text(report), nl=False)


@benchmark.command("calibrate")  # type: ignore[has-type]  # mypy cannot type decorators across the cli import cycle
@click.option(
    "--results-file",
    type=click.Path(exists=True, path_type=Path),
    default=Path("benchmark/results/results.json"),
    help="Path to results JSON (default: ./benchmark/results/results.json)",
)
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Save calibration report to this path",
)
@click.option(
    "--apply",
    "apply_config",
    type=click.Path(path_type=Path),
    default=None,
    help="Write calibrated config to this YAML path",
)
def benchmark_calibrate(
    results_file: Path,
    output_path: Path | None,
    apply_config: Path | None,
) -> None:
    """Calibrate repair routing from benchmark results.

    Analyzes benchmark results to determine optimal engine chains
    per document category and prints recommendations.

    Example:
        socr benchmark calibrate
        socr benchmark calibrate -o calibration.json
        socr benchmark calibrate --apply ~/.config/socr/config.yaml
    """
    from socr.benchmark.calibrate import RepairCalibrator
    from socr.benchmark.runner import BenchmarkResults

    results = BenchmarkResults.load(results_file)
    console.print(f"[bold]Loaded results:[/bold] {len(results.runs)} runs")

    calibrator = RepairCalibrator()
    report = calibrator.calibrate(results)

    # Print engine profiles
    console.print("\n[bold]Engine Profiles[/bold]\n")
    for profile in report.profiles:
        avg_wer = (
            sum(profile.category_wer.values()) / len(profile.category_wer)
            if profile.category_wer
            else float("nan")
        )
        console.print(
            f"  {profile.engine:<12} "
            f"avg_wer={avg_wer:.3f}  "
            f"avg_time={profile.avg_processing_time:.1f}s"
        )
        if profile.failure_mode_recovery:
            for fm, rate in sorted(profile.failure_mode_recovery.items()):
                console.print(f"    {fm}: recovery={rate:.0%}")

    # Print recommended chains
    console.print("\n[bold]Recommended Engine Chains[/bold]\n")
    for category, chain in sorted(report.recommended_chain.items()):
        console.print(f"  {category}: {' -> '.join(chain)}")

    # Save report
    if output_path:
        report.save(output_path)
        console.print(f"\n[bold green]Calibration report saved:[/bold green] {output_path}")

    # Apply to config
    if apply_config:
        import yaml

        config = PipelineConfig()
        calibrator.apply_to_config(report, config)

        config_data = {
            "primary_engine": config.primary_engine.value,
            "fallback_chain": [e.value for e in config.fallback_chain],
        }

        apply_config.parent.mkdir(parents=True, exist_ok=True)
        apply_config.write_text(yaml.dump(config_data, default_flow_style=False))
        console.print(f"[bold green]Config written:[/bold green] {apply_config}")
