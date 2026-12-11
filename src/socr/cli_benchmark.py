"""``benchmark init``, ``binding-coverage`` and ``calibrate`` subcommands.

Moved verbatim out of ``socr.cli``, which re-exports them. ``benchmark run`` and
``benchmark score`` stay in ``socr.cli`` because they call its private
``_print_results_summary`` helper.
"""

import os
import tempfile
from pathlib import Path

import click

from socr.cli_config import benchmark, console
from socr.core.config import EngineType, PipelineConfig


@benchmark.command("init")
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


@benchmark.command("binding-coverage")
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


@benchmark.command("calibrate")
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
    help="Write calibrated config to this YAML path (rewrites YAML without preserving comments)",
)
@click.option(
    "--allow-empty-fallback",
    is_flag=True,
    default=False,
    help="Allow replacing a non-empty fallback_chain with an empty one (single-engine calibration)",
)
def benchmark_calibrate(
    results_file: Path,
    output_path: Path | None,
    apply_config: Path | None,
    allow_empty_fallback: bool,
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

        def _is_valid_engine(name: object) -> bool:
            try:
                EngineType(name)
                return True
            except ValueError:
                return False

        has_valid_scored_profile = any(
            _is_valid_engine(p.engine) and bool(p.category_wer) for p in report.profiles
        )
        if not has_valid_scored_profile:
            raise click.ClickException("No calibrated scored engine profiles available to apply.")

        target_path = apply_config.resolve() if apply_config.is_symlink() else apply_config
        existing_mode: int | None = None
        if target_path.exists():
            if not target_path.is_file():
                raise click.ClickException(f"Config path is not a regular file: {apply_config}")
            try:
                existing_mode = target_path.stat().st_mode & 0o777
            except OSError as exc:
                raise click.ClickException(
                    f"Cannot read existing config {apply_config}: {exc}"
                ) from exc
            if (existing_mode & 0o222) == 0 or not os.access(target_path, os.W_OK):
                raise click.ClickException(f"Config path is not writable: {apply_config}")
            try:
                raw_text = target_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                raise click.ClickException(
                    f"Cannot read existing config {apply_config}: {exc}"
                ) from exc
            try:
                loaded = yaml.safe_load(raw_text)
            except yaml.YAMLError as exc:
                raise click.ClickException(f"Invalid YAML in {apply_config}: {exc}") from exc
            if loaded is None:
                loaded = {}
            if not isinstance(loaded, dict):
                raise click.ClickException(
                    f"Expected a YAML mapping in {apply_config}, got {type(loaded).__name__}"
                )
            config_data = dict(loaded)
        else:
            config_data = {}

        config = PipelineConfig()
        calibrator.apply_to_config(report, config)

        old_primary = config_data.get("primary_engine")
        new_primary = config.primary_engine.value
        new_fallback = [e.value for e in config.fallback_chain]

        if "fallback_chain" in config_data:
            existing_fallback = config_data["fallback_chain"]
            old_fallback_display = existing_fallback
        elif config_data.get("fallback_engine"):
            existing_fallback = [config_data["fallback_engine"]]
            old_fallback_display = existing_fallback
        else:
            existing_fallback = []
            old_fallback_display = "<unset>"

        old_primary_display = old_primary if old_primary is not None else "<unset>"
        console.print(
            f"  primary_engine: {old_primary_display} -> {new_primary}",
            markup=False,
        )
        console.print(
            f"  fallback_chain: {old_fallback_display} -> {new_fallback}",
            markup=False,
        )

        if existing_fallback and not new_fallback and not allow_empty_fallback:
            raise click.ClickException(
                "Refusing to replace non-empty fallback_chain with an empty chain "
                "(single-engine calibration). Pass --allow-empty-fallback to allow."
            )

        console.print("[yellow]Note: --apply rewrites YAML without preserving comments.[/yellow]")

        config_data["primary_engine"] = new_primary
        config_data["fallback_chain"] = new_fallback

        target_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = yaml.safe_dump(config_data, default_flow_style=False, sort_keys=False)
        fd, tmp_name = tempfile.mkstemp(
            dir=target_path.parent, prefix=f".{target_path.name}.", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            try:
                PipelineConfig.from_file(tmp_path)
            except (ValueError, TypeError, KeyError, OSError, yaml.YAMLError) as exc:
                raise click.ClickException(f"Calibrated config failed validation: {exc}") from exc
            if existing_mode is not None:
                os.chmod(tmp_path, existing_mode)
            os.replace(tmp_path, target_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        console.print(f"[bold green]Config written:[/bold green] {apply_config}")
