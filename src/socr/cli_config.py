"""Shared CLI foundations: the ``cli`` and ``benchmark`` Click groups, the console,
the PDF-shortcut group class, the ``process``/``batch`` option set and the engine list.

Leaf module: it imports nothing from ``socr.cli*``. ``socr.cli`` and the ``cli_*``
subcommand modules import from here, so no import cycle exists.
"""

from pathlib import Path

import click
from rich.console import Console

from socr import __version__
from socr.core.config import DEFAULT_GEMINI_MODEL, EngineType, PAGE_JUDGE_TIMEOUT_SEC_DEFAULT
from socr.preflight import CHECK_NAMES

ENGINE_CHOICES = [
    e.value for e in EngineType if e not in (EngineType.DEEPSEEK_VLLM, EngineType.VLLM)
]
# "auto" probes CLI engines in priority order


# --- Shared options ---


def common_options(f):
    """Options shared between process and batch."""
    f = click.option("--primary", type=click.Choice(ENGINE_CHOICES), help="Primary OCR engine")(f)
    f = click.option(
        "--fallback",
        type=click.Choice(ENGINE_CHOICES),
        help=(
            "REMOVED — rejected with an error. No execution path reads it "
            "(GH-142); the agentic ladder's escalation IS the fallback. Use "
            "--primary for the first rung."
        ),
    )(f)
    f = click.option(
        "--no-audit",
        is_flag=True,
        help=(
            "REMOVED — rejected with an error. This flag controlled no path "
            "(GH-139); for the HPC lane use 'hpc.audit_enabled' in a config file."
        ),
    )(f)
    f = click.option(
        "--no-judge-hard-pages",
        is_flag=True,
        help=(
            "REMOVED — rejected with an error. It gated no phase (GH-142); "
            "agentic judges every page. Use --judge-backend heuristic to avoid "
            "VLM judge calls."
        ),
    )(f)
    f = click.option(
        "--dual-pass-tables",
        is_flag=True,
        default=False,
        help=(
            "REMOVED — rejected with an error (GH-1468 / W5-01). "
            "See `socr-refinalize-tables` for an offline Stage-2 table-re-extraction alternative."
        ),
    )(f)
    f = click.option(
        "--no-dual-pass-tables",
        is_flag=True,
        default=False,
        help=(
            "Compatibility no-op: Stage-1 inline dual-pass table crops are retired "
            "(GH-1468 / W5-01). Cannot mask --dual-pass-tables or YAML dual_pass_tables: true."
        ),
    )(f)
    f = click.option(
        "--auto-patch-tables",
        is_flag=True,
        help=(
            "REMOVED — rejected with an error (GH-1468 / W5-01). "
            "See `socr-refinalize-tables` for an offline Stage-2 table-re-extraction alternative."
        ),
    )(f)
    f = click.option(
        "--ocria-table-crops",
        is_flag=True,
        default=False,
        help=(
            "REMOVED — rejected with an error (GH-1468 / W5-01). "
            "See `socr-refinalize-tables` for an offline Stage-2 table-re-extraction alternative."
        ),
    )(f)
    f = click.option(
        "--no-ocria-table-crops",
        is_flag=True,
        default=False,
        help=(
            "Compatibility no-op: Stage-1 inline OCRia table crops are retired "
            "(GH-1468 / W5-01). Cannot mask --ocria-table-crops or YAML ocria_table_crops: true."
        ),
    )(f)
    f = click.option(
        "--ocria-model",
        type=str,
        default=None,
        help=(
            "REMOVED — rejected with an error (GH-1468 / W5-01). "
            "See `socr-refinalize-tables` for an offline Stage-2 table-re-extraction alternative."
        ),
    )(f)
    f = click.option(
        "--ocria-base-url",
        type=str,
        default=None,
        help=(
            "REMOVED — rejected with an error (GH-1468 / W5-01). "
            "See `socr-refinalize-tables` for an offline Stage-2 table-re-extraction alternative."
        ),
    )(f)
    f = click.option(
        "--ocria-second-reader-model",
        type=str,
        default=None,
        help=(
            "REMOVED — rejected with an error (GH-1468 / W5-01). "
            "See `socr-refinalize-tables` for an offline Stage-2 table-re-extraction alternative."
        ),
    )(f)
    f = click.option(
        "--ocria-second-reader-base-url",
        type=str,
        default=None,
        help=(
            "REMOVED — rejected with an error (GH-1468 / W5-01). "
            "See `socr-refinalize-tables` for an offline Stage-2 table-re-extraction alternative."
        ),
    )(f)
    f = click.option(
        "--no-native-first", is_flag=True, help="Disable native-first: run VLM on all pages"
    )(f)
    f = click.option(
        "--native-only",
        is_flag=True,
        help=(
            "Trust the native text layer for ALL born-digital pages — never OCR-enhance them, "
            "even when the layer has known deficiencies (e.g. corrupt-math regions). "
            "Genuine scans still route to OCR normally. "
            "Figure extraction can still run without triggering whole-page OCR. "
            "Incompatible with --no-native-first (that flag wins if both are set)."
        ),
    )(f)
    f = click.option(
        "--recover-corrupt-math/--no-recover-corrupt-math",
        default=None,
        help=(
            "Keep native prose and re-read only positively detected corrupt-font equation "
            "crops with the --math-model endpoint. Retains each crop as ground truth and "
            "marks syntax-valid LaTeX as non-authoritative; the page remains WARNING. "
            "Default: on (owner ruling 2026-09-04, recorded in "
            "docs/log/2026-09-04_corrupt-math-lane-default-on.md). "
            "--no-recover-corrupt-math restores ordinary whole-page routing for "
            "this page (native fallback only if no engine actually runs), with "
            "the corrupt math left as-is."
        ),
    )(f)
    f = click.option(
        "--detect-equations",
        is_flag=True,
        help=(
            "GH-36a: detect display-equation regions on born-digital pages (model-free). "
            "Saves crop PNGs and records provenance; does NOT splice LaTeX (that is GH-36b). "
            "Default off; throughput and quality must be validated before enabling by default."
        ),
    )(f)
    f = click.option(
        "--recover-clean-equations",
        is_flag=True,
        help=(
            "GH-36b: read detected equation crops with the local VLM, validate with pylatexenc "
            "(1A structural gate), and attach 1A-validated LaTeX adjacently to the inlined crop "
            "(1C non-destructive sidecar). Requires --detect-equations. "
            "Bad/hallucinated LaTeX never replaces native text or the crop. "
            "Default off — enable only after throughput is measured on a real corpus "
            "(per consilium 20260615T210537Z-6621)."
        ),
    )(f)
    f = click.option(
        "--no-text-coverage",
        is_flag=True,
        help=(
            "#1050 kill switch: skip the ink-vs-visible-text-layer check on trusted-native "
            "pages. The check is ON by default; a flagged page ships WARNING with the "
            "uncovered region saved as an image, never plain SUCCESS."
        ),
    )(f)
    f = click.option(
        "--native-cell-gating",
        is_flag=True,
        help=(
            "Fail-closed gating for the default-on native per-cell table binding check. "
            "Without this flag the check still runs and records native_cell_binding, "
            "audit events, and tables_trust advisory entries, but never demotes a page. "
            "With this flag, CONTRADICTED, AMBIGUOUS, and skip outcomes demote the page. "
            "Not recommended for French budget documents (RESF / PLFSS style) until the "
            "native-cell binding redesign lands — expect header-label ambiguity there."
        ),
    )(f)
    f = click.option(
        "--no-recover-uncovered-text",
        is_flag=True,
        help=(
            "#1050 step 2 kill switch: do not read an uncovered region's crop with the "
            "local vision model. Recovery is ON by default; a region that is read ships "
            "its words in a marked blockquote, and one that is not keeps step 1's picture."
        ),
    )(f)
    f = click.option(
        "--no-equation-region-lane",
        is_flag=True,
        help=(
            "P4-R kill switch: keep table-free born-digital equation pages in the free "
            "trusted-native lane instead of giving them a region-scoped, crop-backed model "
            "reading. The lane is ON by default and is advisory — it attaches validated "
            "LaTeX beside each equation region and never replaces whole-page native prose. "
            "Pass this to restore the pre-P4-R routing (no model call on equation pages)."
        ),
    )(f)
    f = click.option(
        "--clean-equation-model",
        default=None,
        help=(
            "GH-36b: local Ollama vision model for clean-equation crop → LaTeX "
            "(default: qwen3-vl:30b-a3b-instruct — the validated local instruct VLM). "
            "Never use :8b or the non-instruct :30b. "
            "Cloud opt-in: pass any model name containing 'cloud' explicitly "
            "(refused under --strict-local / --max-cost-per-page 0)."
        ),
    )(f)
    f = click.option(
        "--math-model",
        default=None,
        help=(
            "Ollama-compatible vision model for corrupt-font equation-crop recovery "
            "(default: qwen3-vl:30b-a3b-instruct, local and free; a name containing "
            "'cloud' is a remote model and is refused under --strict-local). "
            "This is a region-only math path, not the whole-page Qwen OCR tier."
        ),
    )(f)
    f = click.option("--timeout", type=int, default=1800, help="Subprocess timeout in seconds")(f)
    f = click.option(
        "--dpi",
        type=int,
        default=None,
        help="Page render DPI for OCR engines (default 200; higher helps local VLMs)",
    )(f)
    f = click.option(
        "--qwen-backend",
        type=click.Choice(["auto", "ollama", "vllm", "api"]),
        default=None,
        help="Backend for the qwen engine",
    )(f)
    f = click.option(
        "--qwen-vllm-url",
        type=str,
        default=None,
        help="OpenAI-compatible base URL of the vLLM server for the agentic VLM "
        "path (HPC), e.g. http://node07:8000/v1. Used when --qwen-backend vllm.",
    )(f)
    f = click.option(
        "--qwen-vllm-model",
        type=str,
        default=None,
        help="HF model id served by vLLM for the agentic VLM path "
        "(default Qwen/Qwen3-VL-30B-A3B-Instruct). Used when --qwen-backend vllm.",
    )(f)
    f = click.option(
        "--gemini-model",
        type=str,
        default=None,
        help=f"Gemini model for the cloud rung (default {DEFAULT_GEMINI_MODEL}).",
    )(f)
    f = click.option(
        "--no-gemma-cloud",
        is_flag=True,
        help=(
            "Disable the Ollama Cloud Gemma vision rung on the agentic ladder "
            "(default: Gemma cloud is on after qwen and marker, before paid Gemini)."
        ),
    )(f)
    f = click.option(
        "--gemma-cloud-model",
        type=str,
        default=None,
        help="Gemma cloud model tag for the Gemma rung (default gemma4:31b-cloud).",
    )(f)
    f = click.option(
        "--qwen-model",
        type=str,
        default=None,
        help=(
            "Qwen model override (e.g. qwen3.5:27b local). A name containing 'cloud' is a "
            "remote model: it is probed with a real generation, and refused under "
            "--strict-local / --max-cost-per-page 0."
        ),
    )(f)
    f = click.option(
        "--save-figures",
        is_flag=True,
        help=(
            "Extract figures and write PNG files with image references. "
            "Does NOT generate VLM caption prose — use --describe-figures for that."
        ),
    )(f)
    f = click.option(
        "--describe-figures",
        is_flag=True,
        help=(
            "Run VLM captions on extracted figures (opt-in; implies --save-figures). "
            "Caption failures never overwrite already-written OCR text."
        ),
    )(f)
    f = click.option(
        "--figure-descriptions/--no-figure-descriptions",
        "figure_descriptions",
        default=None,
        help=(
            "Add a short model-written, number-free description under each figure crop "
            "(chart regions and extracted figures; never whole-page images). ON by default. "
            "Each is labelled model-generated and non-authoritative, validated to contain "
            "no digit or spelled number, and DROPPED if the validator fails after one "
            "retry. Local model only (allowed under --strict-local; no cloud is ever used); "
            "--native-only produces none. Never affects page "
            "status. Disable with --no-figure-descriptions."
        ),
    )(f)
    f = click.option("--reprocess", is_flag=True, help="Reprocess already-processed files")(f)
    f = click.option("--dry-run", is_flag=True, help="List files without processing")(f)
    f = click.option(
        "--allow-missing",
        "allow_missing",
        multiple=True,
        type=click.Choice(CHECK_NAMES),
        help=(
            "Continue although this preflight check finds its tool missing (repeatable). "
            "The run records what it went without in metadata.json (ran_without). "
            "See 'socr preflight'."
        ),
    )(f)
    f = click.option("-q", "--quiet", is_flag=True, help="Suppress non-error output")(f)
    f = click.option("-v", "--verbose", is_flag=True, help="Enable verbose output")(f)
    f = click.option(
        "--config",
        "config_path",
        type=click.Path(exists=True, path_type=Path),
        help="YAML config file",
    )(f)
    f = click.option("--profile", type=str, help="Load ~/.config/socr/{profile}.yaml")(f)
    # Agentic cost-aware routing is the sole default product path.
    f = click.option(
        "--agentic",
        is_flag=True,
        help="Use cost-aware routing (default; retained for command compatibility)",
    )(f)
    f = click.option(
        "--strict-local",
        is_flag=True,
        help="Agentic routing: only local/free rungs, no cloud escalation",
    )(f)
    f = click.option(
        "--judge-backend",
        type=click.Choice(["auto", "vlm", "heuristic"]),
        default="auto",
        help="Quality judge for agentic routing",
    )(f)
    f = click.option(
        "--judge-model",
        type=str,
        default="",
        help="VLM model for the judge (e.g. qwen3.8:27b)",
    )(f)
    f = click.option(
        "--judge-vllm-url",
        type=str,
        default="",
        help=(
            "OpenAI-compatible base URL for the judge (e.g. http://127.0.0.1:8000/v1). "
            "Use where no Ollama daemon exists, such as HPC: without it the judge "
            "cannot resolve a model and silently degrades to heuristics"
        ),
    )(f)
    f = click.option(
        "--judge-vllm-model",
        type=str,
        default="",
        help="Model id served by --judge-vllm-url (e.g. Qwen/Qwen3-VL-30B-A3B-Instruct)",
    )(f)
    f = click.option(
        "--judge-timeout",
        "judge_timeout",
        type=float,
        default=None,
        show_default=str(PAGE_JUDGE_TIMEOUT_SEC_DEFAULT),
        help=(
            "Wall-clock budget (seconds) for one page-judge vision call. "
            "Overridden by SOCR_JUDGE_TIMEOUT unless this flag is given. "
            "Does not change --timeout (engine subprocess) or table-judge timeouts."
        ),
    )(f)
    f = click.option(
        "--max-cost-per-page",
        type=float,
        default=0.0,
        help=(
            "Skip providers above this $/page (0=no cap if omitted; pass 0 "
            "explicitly to also exclude cloud-tier rungs priced at $0, e.g. "
            "qwen-cloud -- GH-154)"
        ),
    )(f)
    f = click.option(
        "--cost-budget",
        type=float,
        default=0.0,
        help="Stop escalating once doc spend hits this $ (0=unlimited)",
    )(f)
    f = click.option(
        "--max-paid-pages",
        type=int,
        default=None,
        help=(
            "Hard cap on Gemini OCR pages per run (single file or whole batch). "
            "Omit for unlimited; 0 means no Gemini pages."
        ),
    )(f)
    f = click.option(
        "--write-manifest",
        is_flag=True,
        help="Write a replayable manifest + blob cache",
    )(f)
    f = click.option(
        "--retry-failed-pages",
        is_flag=True,
        help=(
            "After the page loop, run each page that went through the OCR provider "
            "ladder and failed once more in the same run, ladder reversed; each retry "
            "is recorded on its page. Not available with --hpc-sequential"
        ),
    )(f)
    f = click.option(
        "--table-judge-ladder/--no-table-judge-ladder",
        "table_judge_ladder",
        default=None,
        help=(
            "Gate emitted table pages behind a two-rung acceptance judge "
            "(ollama-cloud glm-5.3-flash, then the gemini CLI) before shipping. "
            "ON by default and fail-closed: a table that cannot be verified "
            "ships UNVERIFIED, never SUCCESS, and a table both readers reject "
            "whose cells a blind third-vendor transcription then reads "
            "differently is WITHHELD -- its content does not ship at all, only a "
            "failure marker plus the page image. --strict-local makes both "
            "rungs unreachable, so every table page is UNVERIFIED. Opt out "
            "with --no-table-judge-ladder."
        ),
    )(f)
    return f


console = Console()


class PDFShortcutGroup(click.Group):
    """Allows PDF paths as shorthand for the process command."""

    def resolve_command(self, ctx: click.Context, args: list[str]) -> tuple:
        if args and args[0].lower().endswith(".pdf"):
            return "process", self.get_command(ctx, "process"), args
        return super().resolve_command(ctx, args)


@click.group(cls=PDFShortcutGroup, invoke_without_command=True)
@click.version_option(version=__version__, prog_name="socr")
@click.pass_context
def cli(ctx: click.Context) -> None:
    """socr — Multi-Engine Document Processing.

    Usage:
        socr paper.pdf                    # Process PDF (shorthand)
        socr process paper.pdf [OPTIONS]  # Full options
        socr batch ./papers/ [OPTIONS]    # Process directory
        socr engines                      # Check engine status
    """
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


@cli.group()
def benchmark() -> None:
    """Benchmark suite for OCR quality evaluation.

    Commands:
        socr benchmark init        Create benchmark set and extract ground truth
        socr benchmark run         Run engines on benchmark papers
        socr benchmark score       Print results summary table
        socr benchmark calibrate   Calibrate repair routing from data
    """
