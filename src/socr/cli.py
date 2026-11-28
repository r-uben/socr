"""CLI for socr — Multi-Engine Document Processing."""

from pathlib import Path

import click
from rich.console import Console

from socr import __version__
from socr import preflight as preflight_checks
from socr.core.config import DEFAULT_GEMINI_MODEL, EngineType, PipelineConfig
from socr.preflight import CHECK_NAMES, any_table_judge_reader_reachable
from socr.review import html as review_html

console = Console()


def format_timings_summary_line(timings_s: dict | None) -> str:
    """CLI summary fragment for VI-B1 exclusive stage wall-clock.

    Empty when no page recorded timings. Prefixed with `` | `` so it appends
    to the existing ``Success | engine | Ns`` line.
    """
    from socr.core.manifest import PAGE_TIMING_EXCLUSIVE_KEYS

    if not timings_s:
        return ""
    parts = [
        f"{key}={float(timings_s.get(key, 0.0) or 0.0):.1f}s" for key in PAGE_TIMING_EXCLUSIVE_KEYS
    ]
    total = float(timings_s.get("total", 0.0) or 0.0)
    return " | " + " ".join(parts) + f" total={total:.1f}s"


ENGINE_CHOICES = [
    e.value for e in EngineType if e not in (EngineType.DEEPSEEK_VLLM, EngineType.VLLM)
]
# "auto" probes CLI engines in priority order


class PDFShortcutGroup(click.Group):
    """Allows PDF paths as shorthand for the process command."""

    def resolve_command(self, ctx: click.Context, args: list[str]) -> tuple:
        if args and args[0].lower().endswith(".pdf"):
            return "process", self.get_command(ctx, "process"), args
        return super().resolve_command(ctx, args)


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
        "--dual-pass-tables/--no-dual-pass-tables",
        default=None,
        help=(
            "Enable/disable signal-triggered dual-pass table extraction "
            "(crop + re-read on fired table-verification/routing signals; default: off)"
        ),
    )(f)
    f = click.option(
        "--auto-patch-tables",
        is_flag=True,
        help=(
            "Allow cell mutations only within an enabled, signal-triggered dual-pass "
            "reread (default: flag-only, never edits)"
        ),
    )(f)
    f = click.option(
        "--ocria-table-crops/--no-ocria-table-crops",
        default=None,
        help=(
            "Use two-reader OCRia-1 + second-reader crop verification in the dual-pass "
            "table-crop lane (default: off)"
        ),
    )(f)
    f = click.option(
        "--ocria-model",
        type=str,
        default=None,
        help="OCRia-1 model tag for table crops (default: llamaindex/ocria-1:bf16)",
    )(f)
    f = click.option(
        "--ocria-base-url",
        type=str,
        default=None,
        help=(
            "OpenAI-compatible vLLM base URL for OCRia-1 "
            "(non-loopback URLs refused under --strict-local)"
        ),
    )(f)
    f = click.option(
        "--ocria-second-reader-model",
        type=str,
        default=None,
        help=(
            "Second independent vision model paired with OCRia-1 on table crops (default: glm-ocr)"
        ),
    )(f)
    f = click.option(
        "--ocria-second-reader-base-url",
        type=str,
        default=None,
        help=(
            "OpenAI-compatible vLLM base URL for the second table-crop reader "
            "(non-loopback URLs refused under --strict-local)"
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


def _explicitly_given(name: str) -> bool:
    """Whether the user actually typed this option, rather than Click defaulting it.

    GH-168. `build_config` assigned several options unconditionally, so a value
    loaded from `--config`/`--profile` was overwritten by the CLI's own default
    even when the user never mentioned the option. Measured before this fix, a
    config file setting all seven lost every one:

        cost_budget 5.0 -> 0.0, max_cost_per_page 0.25 -> 0.0,
        write_manifest True -> False, timeout 999 -> 1800,
        judge_backend heuristic -> auto, judge_model my-judge -> "",
        save_figures True -> False

    A silently ignored setting is the "flag that lies" failure #142 names: the
    user believes a budget is in force and scripts around it.

    Click records where each parameter's value came from, which is the only
    signal that distinguishes "not supplied" from "supplied with the value that
    happens to be the default". Outside a Click context -- a direct call from a
    test or library code -- the caller passed the argument deliberately, so it
    is treated as explicit and behaviour is unchanged.
    """
    ctx = click.get_current_context(silent=True)
    if ctx is None:
        return True
    try:
        from click.core import ParameterSource

        return ctx.get_parameter_source(name) not in (None, ParameterSource.DEFAULT)
    except Exception:
        return True


def build_config(
    primary: str | None = None,
    fallback: str | None = None,
    no_audit: bool = False,
    no_judge_hard_pages: bool = False,
    dual_pass_tables: bool | None = None,
    auto_patch_tables: bool = False,
    ocria_table_crops: bool | None = None,
    ocria_model: str | None = None,
    ocria_base_url: str | None = None,
    ocria_second_reader_model: str | None = None,
    ocria_second_reader_base_url: str | None = None,
    no_native_first: bool = False,
    native_only: bool = False,
    recover_corrupt_math: bool | None = None,
    detect_equations: bool = False,
    recover_clean_equations: bool = False,
    no_equation_region_lane: bool = False,
    equation_region_lane: bool | None = None,
    no_text_coverage: bool = False,
    native_cell_gating: bool = False,
    no_recover_uncovered_text: bool = False,
    clean_equation_model: str | None = None,
    math_model: str | None = None,
    timeout: int = 1800,
    dpi: int | None = None,
    qwen_backend: str | None = None,
    qwen_vllm_url: str | None = None,
    qwen_vllm_model: str | None = None,
    gemini_model: str | None = None,
    no_gemma_cloud: bool = False,
    gemma_cloud_model: str | None = None,
    qwen_model: str | None = None,
    save_figures: bool = False,
    describe_figures: bool = False,
    figure_descriptions: bool | None = None,
    reprocess: bool = False,
    dry_run: bool = False,
    quiet: bool = False,
    verbose: bool = False,
    config_path: Path | None = None,
    profile: str | None = None,
    output_dir: Path | None = None,
    agentic: bool = False,
    strict_local: bool = False,
    judge_backend: str = "auto",
    judge_model: str = "",
    judge_vllm_url: str = "",
    judge_vllm_model: str = "",
    max_cost_per_page: float = 0.0,
    cost_budget: float = 0.0,
    max_paid_pages: int | None = None,
    write_manifest: bool = False,
    retry_failed_pages: bool = False,
    table_judge_ladder: bool | None = None,
) -> PipelineConfig:
    """Build PipelineConfig from CLI options."""
    if config_path or profile:
        try:
            config = PipelineConfig.load(profile=profile, config_path=config_path)
        except FileNotFoundError as e:
            raise click.ClickException(str(e))
    else:
        config = PipelineConfig()

    if primary:
        config.primary_engine = EngineType(primary)
    if fallback:
        # GH-142. The FOURTH instance, found by the same sweep (cubic on #516).
        # `--fallback` set `fallback_engine`, a property whose setter writes
        # `fallback_chain`. Across the whole source tree that field is read in
        # exactly three places: twice inside `_run_fingerprint`, and once in
        # `benchmark calibrate --apply-config`, which serialises a FRESH
        # PipelineConfig and never sees this value. No execution path reads it.
        #
        # Same shape as --no-judge-hard-pages, and the same consequence: it
        # changes the run identity without changing behaviour, so it invalidates
        # terminal pages and buys a reprocess that produces the same output. The
        # multi-engine fallback branches it steered were deleted in #298; the
        # agentic ladder supersedes them.
        raise click.UsageError(
            "--fallback no longer does anything and has been rejected rather "
            "than silently ignored (GH-142).\n"
            "\n"
            "It set PipelineConfig.fallback_engine (writing fallback_chain), a "
            "value no execution path reads: the multi-engine fallback branches "
            "that consumed it were removed in #298. Its only remaining readers "
            "are the run fingerprint and a benchmark report.\n"
            "\n"
            "So passing it did not change which engines ran -- it changed the run "
            "identity, invalidating already-completed pages and forcing a "
            "reprocess that produces the same output.\n"
            "\n"
            "In agentic mode -- the default -- escalation IS the fallback: a page "
            "moves to the next rung because a judge rejected the current one. "
            "Use --primary to choose the first rung, --strict-local to keep the "
            "ladder on local rungs, and --table-judge-ladder to change the "
            "table-judge order."
        )
    if no_audit:
        # GH-139. `--no-audit` advertised "skip quality audit stage" and set
        # `audit_enabled=False`, but every consumer of that field is gone: the four
        # gates the issue cited (multi-engine scoring, single-engine scoring, the
        # hard-page judge, repair) lived in the legacy branches that #298 deleted.
        # `PipelineConfig.audit_enabled` has since been DELETED outright, so there
        # is no longer even a field to set.
        #
        # So the flag does not merely fail on the agentic path, as the issue
        # originally framed it: it is inert in EVERY mode -- including HPC, which
        # `@common_options` also exposes it on. HPC's audit IS separable, but it is
        # gated by `config.hpc.audit_enabled` (hpc_pipeline.py:199), a different
        # field this flag never wrote to. Silently accepting it
        # would leave a user believing a constraint is in force and scripting
        # around it, which is the exact failure #142 calls "a flag that lies is
        # worse than a missing flag".
        #
        # Resolution 1 of the issue's own preference order: reject it, loudly.
        # The flag is kept (rather than deleted) so existing scripts get this
        # explanation instead of click's bare "no such option".
        raise click.UsageError(
            "--no-audit no longer does anything and has been rejected rather than "
            "silently ignored (GH-139).\n"
            "\n"
            "It set PipelineConfig.audit_enabled, a field with no remaining "
            "consumer: the gates that once read it (multi-engine scoring, "
            "single-engine scoring, the hard-page judge, repair) were removed in "
            "#298, and the field itself is now deleted.\n"
            "\n"
            "In agentic mode -- the default -- there is no audit stage to skip: the "
            "judge IS the routing algorithm. Escalation happens because a judge "
            "rejected a rung, so with no gate there is no accept/escalate signal "
            "for the ladder to act on.\n"
            "\n"
            "The HPC lane does have a separable audit stage, gated by the DIFFERENT "
            "setting 'hpc.audit_enabled' -- which this flag never wrote to. Set it "
            "in a config file if that is what you wanted.\n"
            "\n"
            "To reduce model spend, use --strict-local (no cloud egress), "
            "--max-cost-per-page, or --cost-budget."
        )
    if no_judge_hard_pages:
        # GH-142. The sweep this issue asked for found the third instance of the
        # class, and this is it. `--no-judge-hard-pages` advertised "skip the
        # hard-page judge" and set `config.judge_hard_pages = False`. Nothing
        # reads that field to gate anything: the phase it named is gone, and the
        # ONLY remaining read is `_run_fingerprint`, which copies it into the
        # run identity.
        #
        # That makes it worse than inert. Toggling it changes no behaviour but
        # DOES change the fingerprint, so it invalidates every terminal page and
        # forces a full reprocess that produces byte-identical output -- a flag
        # that costs the user a rerun to buy nothing.
        #
        # Resolution 1 of the issue's preference order, as #139 did for
        # --no-audit: reject it, loudly, and keep the flag so existing scripts
        # get this explanation rather than click's bare "no such option".
        raise click.UsageError(
            "--no-judge-hard-pages no longer does anything and has been rejected "
            "rather than silently ignored (GH-142).\n"
            "\n"
            "It set PipelineConfig.judge_hard_pages, which no longer gates any "
            "phase: the separate hard-page judging pass it named was removed, and "
            "the field's only remaining reader is the run fingerprint.\n"
            "\n"
            "So passing it did not skip anything -- it changed the run identity, "
            "invalidating already-completed pages and forcing a reprocess that "
            "produces the same output.\n"
            "\n"
            "In agentic mode -- the default -- every page is judged by "
            "construction: the judge IS the routing algorithm, so there is no "
            "separate hard-page pass to opt out of.\n"
            "\n"
            "To spend less on judging, use --judge-backend heuristic (no VLM "
            "calls), or --strict-local / --max-cost-per-page / --cost-budget to "
            "bound model spend overall."
        )
    if dual_pass_tables is not None and _explicitly_given("dual_pass_tables"):
        config.dual_pass_tables = dual_pass_tables
    if auto_patch_tables:
        config.auto_patch_tables = True
    if ocria_table_crops is not None and _explicitly_given("ocria_table_crops"):
        if ocria_table_crops and _explicitly_given("dual_pass_tables") and not dual_pass_tables:
            raise click.UsageError(
                "--ocria-table-crops cannot be combined with --no-dual-pass-tables "
                "(OCRia table-crop verification runs inside the dual-pass crop lane)."
            )
        config.ocria_table_crops = ocria_table_crops
        if ocria_table_crops and not _explicitly_given("dual_pass_tables"):
            config.dual_pass_tables = True
    if ocria_model is not None:
        config.ocria_model = ocria_model
    if ocria_base_url is not None:
        config.ocria_base_url = ocria_base_url
    if ocria_second_reader_model is not None:
        config.ocria_second_reader_model = ocria_second_reader_model
    if ocria_second_reader_base_url is not None:
        config.ocria_second_reader_base_url = ocria_second_reader_base_url
    _given_ocria_subflags = [
        flag
        for name, flag in (
            ("ocria_model", "--ocria-model"),
            ("ocria_base_url", "--ocria-base-url"),
            ("ocria_second_reader_model", "--ocria-second-reader-model"),
            ("ocria_second_reader_base_url", "--ocria-second-reader-base-url"),
        )
        if _explicitly_given(name)
    ]
    if _given_ocria_subflags and not config.ocria_table_crops:
        console.print(
            "[yellow]Warning:[/yellow] "
            + ", ".join(_given_ocria_subflags)
            + " ignored without --ocria-table-crops."
        )
    if no_native_first:
        config.native_first = False
    if native_only and no_native_first:
        # Incoherent combination: --no-native-first forces OCR on all pages,
        # so --native-only has no effect. Warn and let --no-native-first win.
        console.print(
            "[yellow]Warning:[/yellow] --native-only and --no-native-first are incompatible. "
            "--no-native-first takes precedence (all pages sent to OCR)."
        )
    elif native_only:
        config.native_only = True
    if recover_corrupt_math is not None and _explicitly_given("recover_corrupt_math"):
        config.recover_corrupt_math = recover_corrupt_math
    if detect_equations:
        config.detect_equations = True
    if recover_clean_equations:
        config.recover_clean_equations = True
    # P4-R. Two spellings, one field: ``--no-equation-region-lane`` is the CLI
    # kill switch click passes as ``no_equation_region_lane``, while
    # ``equation_region_lane`` is the direct programmatic override. Both are
    # tri-state by omission: an unpassed flag leaves whatever the YAML/profile
    # set, so the kill switch cannot silently re-enable a lane a config file
    # turned off.
    if no_equation_region_lane:
        config.equation_region_lane = False
    if equation_region_lane is not None:
        config.equation_region_lane = equation_region_lane
    if no_text_coverage:
        config.check_text_coverage = False
    if native_cell_gating:
        config.native_cell_gating = True
    if no_recover_uncovered_text:
        config.recover_uncovered_text = False
    if clean_equation_model is not None:
        config.clean_equation_model = clean_equation_model
    if math_model is not None:
        config.math_model = math_model

    if _explicitly_given("timeout"):
        config.timeout = timeout
    if dpi is not None:
        config.render_dpi = dpi
    if qwen_backend is not None:
        config.qwen_backend = qwen_backend
    if qwen_vllm_url is not None:
        config.qwen_vllm_url = qwen_vllm_url
    if qwen_vllm_model is not None:
        config.qwen_vllm_model = qwen_vllm_model
    if gemini_model is not None:
        config.gemini_model = gemini_model
    if no_gemma_cloud:
        config.enable_gemma_cloud = False
    if gemma_cloud_model is not None:
        config.gemma_cloud_model = gemma_cloud_model
        config.gemma_cloud_model_pinned = True
    if qwen_model is not None:
        config.qwen_model = qwen_model
        config.qwen_model_pinned = True
    # --describe-figures implies --save-figures: captions require PNGs on disk.
    if describe_figures:
        config.save_figures = True
        config.describe_figures = True
    else:
        # GH-168: only overwrite what the user actually asked for. `--describe-figures`
        # implies `save_figures`, so its absence must not silently clear a
        # `save_figures: true` loaded from a config file -- nor turn
        # `describe_figures` off when the file asked for it and the flag was not
        # typed either way.
        if _explicitly_given("save_figures"):
            config.save_figures = save_figures
        if _explicitly_given("describe_figures"):
            config.describe_figures = False
    # GH-469: the same gate as the seven GH-168 measured. These four are
    # `is_flag`, so an absent flag arrives as False and overwrote a profile's
    # `quiet: true` / `reprocess: true` / `dry_run: true` / `verbose: true`.
    # `from_file` loads them generically (#240), so they were loadable and then
    # silently discarded -- the same class, just missed because #168 gated only
    # the fields its reproduction happened to name.
    for _flag_name, _flag_value in (
        ("reprocess", reprocess),
        ("dry_run", dry_run),
        ("quiet", quiet),
        ("verbose", verbose),
    ):
        if _explicitly_given(_flag_name):
            setattr(config, _flag_name, _flag_value)

    # Agentic cost-aware routing is the sole default; --agentic is a backward-compatibility no-op.
    # The config default (True from PipelineConfig or loaded YAML) is always used.
    if strict_local:
        config.strict_local = True
    if _explicitly_given("judge_backend"):
        config.judge_backend = judge_backend
    if _explicitly_given("judge_model"):
        config.judge_model = judge_model
    if _explicitly_given("judge_vllm_url"):
        config.judge_vllm_url = judge_vllm_url
    if _explicitly_given("judge_vllm_model"):
        config.judge_vllm_model = judge_vllm_model
    if _explicitly_given("max_cost_per_page"):
        config.max_cost_per_page = max_cost_per_page
        config.max_cost_per_page_pinned = True
    if _explicitly_given("cost_budget"):
        config.cost_budget = cost_budget
    if _explicitly_given("max_paid_pages"):
        config.max_paid_pages = int(max_paid_pages) if max_paid_pages is not None else 0
        config.max_paid_pages_pinned = True
    if _explicitly_given("write_manifest"):
        config.write_manifest = write_manifest
    if _explicitly_given("retry_failed_pages"):
        config.retry_failed_pages = retry_failed_pages
    # P1 (owner ruling Q3): tri-state. Now that the config default is True,
    # a plain boolean CLI parameter could no longer express "the user said
    # nothing" -- an omitted flag would arrive as False and clobber a YAML
    # ``table_judge_ladder: true`` back off (and, before the flip, an omitted
    # flag could not express an explicit off at all). ``None`` means the user
    # typed neither spelling, so whatever the config file said survives; either
    # spelling is an explicit instruction and wins.
    if table_judge_ladder is not None:
        config.table_judge_ladder = bool(table_judge_ladder)
    if figure_descriptions is not None and _explicitly_given("figure_descriptions"):
        config.describe_figure_crops = bool(figure_descriptions)

    if output_dir:
        config.output_dir = output_dir

    return config


def _report_strict_local_ladder_diagnostic(config: PipelineConfig) -> None:
    """Report startup diagnostic when strict_local and table_judge_ladder are both active.

    When table_judge_ladder and strict_local are both true, both table-judge
    rungs are cloud services (ollama-cloud, gemini CLI). Under strict_local,
    neither rung can be reached, so every table page will be demoted to
    TABLE_UNVERIFIED and documents containing table pages cannot finish cleanly
    (table-free documents can still finish cleanly). Dropping either flag is the
    opt-out.

    Cold review round 1, finding 3: ``--dry-run`` is checked HERE rather than
    at each call site. ``process`` returns at its own dry-run gate before
    reaching this helper, but ``batch`` defers dry-run to ``process_batch``, so
    a call-site-only rule made the two commands disagree -- ``socr batch
    --dry-run --strict-local --table-judge-ladder`` printed a startup warning
    about a run it was never going to start.
    """
    if config.dry_run:
        return
    if config.table_judge_ladder and config.strict_local and not config.quiet:
        console.print(
            "[yellow]Notice:[/yellow] --table-judge-ladder and --strict-local are both enabled. "
            "Both table-judge rungs are cloud services, so every table page will be "
            "TABLE_UNVERIFIED and documents containing table pages cannot finish cleanly "
            "(table-free documents can still finish cleanly). "
            "To resolve, drop either flag (--strict-local or --no-table-judge-ladder)."
        )


def _report_no_reader_ladder_diagnostic(config: PipelineConfig) -> None:
    """P1 (owner ruling Q3): say so when the ladder is on and nobody can judge.

    The flip makes "verified or labelled" the out-of-box contract. On a machine
    with no reachable reader rung -- air-gapped, no subscription, daemon down --
    that contract means every table page ships UNVERIFIED and no document with
    a table finishes clean. The ruling is that this is correct behaviour, and
    that the user must be TOLD, at startup, with the cause and the exact
    opt-out; experiencing it as an unexplained regression is the failure mode
    the line exists to prevent.

    Suppressed by ``--quiet`` and ``--dry-run`` (one rule, in one place, as the
    strict-local helper does), and by ``strict_local``, which already gets the
    more specific line above.
    """
    if config.dry_run or config.quiet or not config.table_judge_ladder:
        return
    if config.strict_local:
        return
    if any_table_judge_reader_reachable(config):
        return
    console.print(
        "[yellow]Notice:[/yellow] the table-judge ladder is on (default) but no judge rung is "
        "reachable, so every table page will ship UNVERIFIED and no document containing a "
        "table can finish cleanly. Cause: neither the ollama-cloud rung "
        f"({config.table_judge_rung1_model}) nor the CLI rung "
        f"({config.table_judge_rung2_binary}) answered a reachability check. "
        "To opt out and ship tables unjudged, pass --no-table-judge-ladder."
    )


def _print_preflight_report(checks, allowed) -> None:
    for line in preflight_checks.format_report(checks, allowed):
        console.print(line, markup=False, highlight=False, soft_wrap=True)


def _preflight_gate(config: PipelineConfig, pipeline, allow_missing: tuple[str, ...]) -> None:
    """#1080: stop the run before any page when a needed tool is missing.

    Folds the strict-local and no-reader startup notices into the same report.
    A miss the operator allowed (``--allow-missing``) continues and is set on
    ``pipeline.ran_without``, which ``_write_metadata`` records. The opt-out is a
    CLI flag only, not a config field: a profile must not silently disable a check. ``--dry-run`` never probes: the
    caller has already returned for ``process``, and ``batch`` defers it to
    ``process_batch``, so it is checked here once for both.
    """
    if config.dry_run:
        return
    checks = preflight_checks.run_preflight(config, pipeline)
    blocking = preflight_checks.missing_checks(checks, allow_missing)
    pipeline.ran_without = preflight_checks.ran_without(checks, allow_missing)
    if blocking or pipeline.ran_without or not config.quiet:
        _print_preflight_report(checks, allow_missing)
    if blocking:
        names = ", ".join(c.name for c in blocking)
        raise click.ClickException(
            f"preflight: needed tool missing ({names}); no page was processed. "
            "Fix it, or opt out per tool with --allow-missing <name>."
        )


# --- Commands ---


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


@cli.command()
@click.argument("pdf_path", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output-dir", type=click.Path(path_type=Path), help="Output directory")
@click.option("--hpc-sequential", is_flag=True, help="Use HPC sequential pipeline (vLLM)")
@click.option("--unified", is_flag=True, help="Agentic orchestrator (compatibility)")
@common_options
def process(
    pdf_path: Path,
    output_dir: Path | None,
    hpc_sequential: bool = False,
    unified: bool = False,
    **kwargs,
) -> None:
    """Process a single PDF document.

    Uses cost-aware agentic routing: the judge accepts each page or escalates
    through the provider ladder.

    Example:
        socr process paper.pdf -o ./results/
        socr paper.pdf --primary gemini --quiet
        socr paper.pdf --hpc-sequential --save-figures
        socr paper.pdf --unified
    """
    allow_missing = kwargs.pop("allow_missing", ())
    config = build_config(output_dir=output_dir, **kwargs)
    # HPCPipeline has no agentic page loop, so the option would do nothing there.
    # Refused before --dry-run returns, so a dry run does not preview a lie.
    if (hpc_sequential or config.hpc.enabled) and config.retry_failed_pages:
        raise click.UsageError("--retry-failed-pages is not supported with --hpc-sequential.")

    # GH-368: --dry-run was consulted only inside process_batch, so
    # `socr process <pdf> --dry-run` ran the full real pipeline -- a supposedly
    # dry test OCR'd a PDF for ~56s. Silently ignoring a flag the user typed
    # breaks the no-silent-failure rule this repo holds everywhere else.
    #
    # Placed before AUTO-engine resolution deliberately: that probes the
    # installed engines, and a dry run should not touch the machine at all.
    if config.dry_run:
        if not config.quiet:
            size_mb = pdf_path.stat().st_size / (1024 * 1024)
            console.print("[blue]Would process 1 file:[/blue]")
            console.print(f"  {pdf_path.name} ({size_mb:.1f} MB)")
            # GH-401 review, second pass. Report the destination the REAL run
            # would use, by calling the pipeline's own resolver rather than
            # re-deriving it here. `-o` is verbatim; a user-set non-sentinel
            # config.output_dir is verbatim; otherwise it is <input-parent>/ocr/,
            # NOT the legacy `output` sentinel.
            #
            # My first pass swapped "None" for that sentinel and was still
            # wrong: a dry run that misdescribes the run it previews is the same
            # failure as the flag being inert, one step smaller.
            from socr.pipeline.orchestrator import UnifiedPipeline as _Pipe

            # pdf_path itself, exactly as process() passes it (orchestrator.py:643).
            # Passing .parent diverges whenever pdf_path is a directory: the
            # preview would resolve <parent>/ocr while the run resolves
            # <directory>/ocr. Same resolver AND same argument, or the two can
            # still disagree.
            resolved_out = _Pipe(config)._resolve_output_root(pdf_path, output_dir)
            # soft_wrap: a long temp path wrapped mid-string otherwise, which
            # breaks anything reading the destination back out of the output.
            console.print(f"[blue]Output:[/blue] {resolved_out}", soft_wrap=True)
        return

    # GH-517: `hpc.enabled` selects the HPC lane, from a config file as well as
    # from the flag. It was written here and read NOWHERE, so `hpc.enabled: true`
    # in a YAML did nothing and the lane was reachable only through
    # `--hpc-sequential`. A config key that looks like a switch and is not one
    # misleads exactly the way a flag does (GH-142's whole thesis), and its
    # sibling `hpc.audit_enabled` IS read (hpc_pipeline.py), which made the dead
    # ones more convincing, not less.
    if hpc_sequential:
        config.hpc.enabled = True
        config.hpc.sequential = True

    if config.hpc.enabled:
        from socr.pipeline.hpc_pipeline import HPCPipeline

        # `sequential` is the only HPC mode there is: HPCPipeline exists for
        # sequential model loading on a single GPU, and no other path reads the
        # field. Setting it False asked for a mode that does not exist, and
        # silently running the sequential one anyway would be the "flag that
        # lies" failure at the YAML layer -- so it is refused, not ignored.
        if not config.hpc.sequential:
            raise click.UsageError(
                "hpc.sequential: false is not supported (GH-517).\n"
                "\n"
                "The HPC lane has one mode -- sequential model loading for a "
                "single GPU -- and HPCPipeline implements only that. Nothing "
                "reads the field to select anything else, so accepting false "
                "would run the sequential pipeline while your config said "
                "otherwise.\n"
                "\n"
                "Omit the key -- it defaults to true (GH-536) -- or set "
                "'hpc.sequential: true'. To use the default agentic pipeline "
                "instead, set 'hpc.enabled: false'."
            )

        pipeline = HPCPipeline(config)
        _preflight_gate(config, pipeline, allow_missing)
    else:
        # Resolve AUTO only for the lane that uses it (cubic P2 on #535).
        # `HPCPipeline` reads its models from `config.hpc`, never
        # `primary_engine`, so probing the engine registry for an HPC run cost
        # startup latency to pick a value nothing would read.
        if config.primary_engine == EngineType.AUTO:
            from socr.engines.registry import resolve_auto_engine_for_config

            config.primary_engine = resolve_auto_engine_for_config(config)
            if not config.quiet:
                console.print(f"[dim]Auto-selected engine: {config.primary_engine.value}[/dim]")

        # UnifiedPipeline is the sole orchestrator: analyze -> agentic -> assemble.
        # --unified is kept as a backwards-compatible no-op.
        from socr.pipeline.orchestrator import UnifiedPipeline

        pipeline = UnifiedPipeline(config)
        _preflight_gate(config, pipeline, allow_missing)

    try:
        result = pipeline.process(pdf_path, output_dir)
        # #728: a skip reports a PREVIOUS run's outcome; nothing was attempted,
        # so nothing failed. It used to fall through to "Processing failed: None"
        # and exit 1 on every re-invocation. Batch already treats skipped files
        # as neither completed nor failed; this matches it.
        from socr.core.result import DocumentStatus

        if result.status is DocumentStatus.SKIPPED:
            # A clean skip exits 0. A skip of a document whose last run was
            # PARTIAL keeps GH-177's nonzero exit -- with a real reason now, not
            # "Processing failed: None" (#728 review).
            if result.error:
                console.print(f"[yellow]Skipped:[/yellow] {result.error}")
                raise SystemExit(1)
            return
        if not result.success:
            from ocr_output_contract import Status

            from socr.core.result import LOST_CONTENT_NOTE, contract_status_for

            # GH-177: ONE exit policy for `process` and `batch`. This used to
            # exit 0 on AUDIT_FAILED unless the error carried LOST_CONTENT_NOTE,
            # while batch mapped the same status to PARTIAL and exited 1 -- so a
            # script wrapping `socr process` and one wrapping `socr batch` saw
            # OPPOSITE signals for the same document. The contract's RunOutcome
            # docstring is explicit that the policy is uniform and that a
            # partial document exits nonzero, and batch was the half obeying it.
            #
            # A partial run still WRITES its output; the nonzero code says
            # "usable, but do not treat this as clean", which is what a wrapping
            # script needs to branch on.
            doc_status = contract_status_for(result)
            if doc_status is Status.PARTIAL:
                if result.error and LOST_CONTENT_NOTE in result.error:
                    raise click.ClickException(
                        f"Completed but lost content: {result.error}. "
                        "Output written; see audit_log.json."
                    )
                # Lost content is not a different exit code -- both are nonzero
                # -- but it must not read like an ordinary warning.
                console.print(
                    "[yellow]Completed with warnings:[/yellow] some pages failed "
                    "audit; output written. See audit_log.json."
                )
                raise SystemExit(1)
            raise click.ClickException(f"Processing failed: {result.error}")
    except KeyboardInterrupt:
        console.print("\n[yellow]Cancelled[/yellow]")
        raise click.Abort()


@cli.command("preflight")
@common_options
def preflight_cmd(**kwargs) -> None:
    """Check that every tool this run's flags and config need is present.

    Prints present / missing per check and exits 0 when nothing needed is
    missing (or every miss is named in --allow-missing), non-zero otherwise.
    The same report 'socr process' and 'socr batch' print before any page.

    Example:
        socr preflight
        socr preflight --native-only
        socr preflight --allow-missing tesseract
    """
    allow_missing = kwargs.pop("allow_missing", ())
    config = build_config(**kwargs)
    if config.primary_engine == EngineType.AUTO and not config.hpc.enabled:
        from socr.engines.registry import resolve_auto_engine_for_config

        config.primary_engine = resolve_auto_engine_for_config(config)
    from socr.pipeline.orchestrator import UnifiedPipeline

    checks = preflight_checks.run_preflight(config, UnifiedPipeline(config))
    _print_preflight_report(checks, allow_missing)
    blocking = preflight_checks.missing_checks(checks, allow_missing)
    if blocking:
        raise SystemExit(1)


@cli.command()
@click.argument("pdf_dir", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output-dir", type=click.Path(path_type=Path), help="Output directory")
@click.option("--limit", type=int, help="Maximum number of PDFs to process")
@click.option("--unified", is_flag=True, help="Agentic orchestrator (compatibility)")
@common_options
def batch(
    pdf_dir: Path,
    output_dir: Path | None,
    limit: int | None,
    unified: bool = False,
    **kwargs,
) -> None:
    """Process all PDFs in a directory.

    Supports incremental processing — unchanged files are skipped
    (use --reprocess to force).

    Example:
        socr batch ~/Papers/ -o ./results/
        socr batch ~/Papers/ --dry-run
        socr batch ~/Papers/ --unified
    """
    allow_missing = kwargs.pop("allow_missing", ())
    config = build_config(output_dir=output_dir, **kwargs)

    # GH-517 (cubic P2 on #535): `hpc.enabled` is authoritative for `process`
    # now, and `batch` does not implement the HPC lane -- `HPCPipeline` has no
    # `process_batch`. Accepting the config here would run the agentic pipeline
    # while the config asked for HPC, which is the same silent-ignore this
    # ticket exists to remove, created by fixing it one command over.
    #
    # Refused rather than routed: routing would mean inventing a batch loop for
    # a pipeline that has none, which is a feature, not a bug fix.
    if config.hpc.enabled:
        raise click.UsageError(
            "hpc.enabled is set, but 'socr batch' does not implement the HPC "
            "lane (GH-517).\n"
            "\n"
            "HPCPipeline has no batch entry point. Running the batch anyway "
            "would use the ordinary agentic pipeline while your config asked "
            "for HPC.\n"
            "\n"
            "Process the files one at a time with 'socr process <PDF> "
            "--hpc-sequential', or set 'hpc.enabled: false' to batch with the "
            "default pipeline."
        )

    # Resolve AUTO engine
    if config.primary_engine == EngineType.AUTO:
        from socr.engines.registry import resolve_auto_engine_for_config

        config.primary_engine = resolve_auto_engine_for_config(config)
        if not config.quiet:
            console.print(f"[dim]Auto-selected engine: {config.primary_engine.value}[/dim]")

    # UnifiedPipeline is the sole orchestrator: analyze -> agentic -> assemble.
    # --unified is a no-op kept for backwards compatibility.
    from socr.pipeline.orchestrator import UnifiedPipeline

    pipeline = UnifiedPipeline(config)
    _preflight_gate(config, pipeline, allow_missing)

    # Handle --limit by pre-filtering
    if limit:
        pdfs = sorted(pdf_dir.glob("*.pdf"))[:limit]
        if not pdfs:
            console.print("[yellow]No PDF files found[/yellow]")
            return
        import tempfile

        # DATA-LOSS FIX (round-3 HIGH): the limited PDFs are symlinked into a
        # TemporaryDirectory that is destroyed on block exit. If we passed
        # output_dir=None, process_batch would resolve the output root relative
        # to that tmpdir (<tmpdir>/ocr) and ALL output would be deleted on exit.
        # Resolve the REAL, persistent output root from the ORIGINAL pdf_dir
        # FIRST (honoring -o and any non-default configured output_dir via the
        # pipeline's own resolver) and pass it as a concrete dir, so output is
        # written next to the real input, never into the ephemeral tmpdir.
        persistent_out = pipeline._resolve_output_root(pdf_dir, output_dir)
        with tempfile.TemporaryDirectory() as tmpdir:
            limited_dir = Path(tmpdir)
            for pdf in pdfs:
                (limited_dir / pdf.name).symlink_to(pdf)
            pipeline.process_batch(limited_dir, persistent_out)
    else:
        pipeline.process_batch(pdf_dir, output_dir)

    # Canon uniform exit policy: nonzero if ANY file failed or was partial.
    # The batch path previously always exited 0 even on total failure.
    if pipeline.last_outcome.exit_code != 0:
        raise SystemExit(pipeline.last_outcome.exit_code)


@cli.command()
@click.option(
    "--config",
    "library_config",
    type=click.Path(path_type=Path),
    default=None,
    help="Papers library config (default: ~/papers/config.yaml)",
)
@click.option("--dry-run", is_flag=True, help="Print what would be processed; write nothing")
@click.option("--rerun", "rerun_stem", metavar="STEM", help="Re-process STEM into staging")
@click.option("--promote", "promote_stem", metavar="STEM", help="Archive old STEM, install staged")
@click.option("--primary", type=click.Choice(ENGINE_CHOICES), help="Primary OCR engine")
@click.option("--profile", type=str, help="Load ~/.config/socr/{profile}.yaml pipeline profile")
@click.option(
    "--allow-missing",
    "allow_missing",
    multiple=True,
    type=click.Choice(CHECK_NAMES),
    help="Continue although this preflight check finds its tool missing (repeatable).",
)
def library(
    library_config: Path | None,
    dry_run: bool,
    rerun_stem: str | None,
    promote_stem: str | None,
    primary: str | None,
    profile: str | None,
    allow_missing: tuple[str, ...] = (),
) -> None:
    """Process the papers library described by its own config (GH-964).

    New PDFs (no text directory yet) are written straight into the library.
    An existing text directory is never overwritten: --rerun STEM processes
    into staging and lists the paper as awaiting approval; --promote STEM
    moves the old copy into the archive (never deleting) and installs the
    staged one. The index files are refreshed after every run.

    Example:
        socr library --dry-run
        socr library --rerun some-paper
        socr library --promote some-paper
    """
    from socr import library as lib

    if rerun_stem is not None and promote_stem is not None:
        raise click.UsageError("--rerun and --promote are separate steps; give one")
    try:
        cfg = lib.load_library_config(library_config or lib.DEFAULT_CONFIG_PATH)
    except lib.LibraryConfigError as e:
        raise click.ClickException(str(e))

    def make_process(reprocess: bool):
        config = build_config(primary=primary, profile=profile, reprocess=reprocess)
        if config.hpc.enabled:
            raise click.UsageError(
                "hpc.enabled is set; 'socr library' uses the batch pipeline, which has no HPC lane"
            )
        from socr.pipeline.orchestrator import UnifiedPipeline

        pipeline = UnifiedPipeline(config)
        _preflight_gate(config, pipeline, allow_missing)
        return lambda pdf, out_root: pipeline.process(pdf, out_root, scan_root=pdf.parent)

    def failed(result) -> bool:
        from socr.core.result import DocumentStatus

        if result.status is DocumentStatus.SKIPPED:
            return bool(getattr(result, "error", None))
        return not result.success

    failures: list[str] = []
    processed: set[str] = set()
    try:
        lib.check_stem_collisions(cfg)
        if dry_run:
            # Read-only: no lock, no recovery, no index.
            if promote_stem is not None:
                lib.check_promote(cfg, promote_stem)
                console.print(f"[dim]would promote {promote_stem} from {cfg.staging_dir}[/dim]")
            elif rerun_stem is not None:
                lib.check_rerun(cfg, rerun_stem, after_recovery=True)
                console.print(f"[dim]would re-process {rerun_stem} into {cfg.staging_dir}[/dim]")
            else:
                todo, blocked = lib.pending_pdfs(cfg)
                for pdf in blocked:
                    console.print(
                        f"[yellow]blocked {pdf.stem}:[/yellow] {lib.blocked_reason(cfg, pdf.stem)}"
                    )
                for pdf in todo:
                    console.print(f"would process {pdf}")
                console.print(f"[dim]{len(todo)} to process, {len(blocked)} blocked[/dim]")
            return
        with lib.library_lock(cfg):
            note = lib.recover_promotion(cfg)
            if note:
                console.print(f"[yellow]{note}[/yellow]")
            try:
                if promote_stem is not None:
                    archived, installed = lib.promote(cfg, promote_stem)
                    processed.add(promote_stem)
                    console.print(f"Installed {installed}")
                    if archived:
                        console.print(f"Old copy archived at {archived}")
                elif rerun_stem is not None:
                    result = lib.rerun(cfg, make_process(True), rerun_stem)
                    if failed(result):
                        failures.append(rerun_stem)
                    # #1145: ask the library whether anything is actually promotable instead
                    # of announcing that there is. A re-run whose document came back
                    # unreadable stages a ``[document failed: …]`` mark, which the gate
                    # refuses -- so "awaiting approval: --promote <stem>" invited a command
                    # that now fails, and before this ticket it invited one that ARCHIVED
                    # the real text and installed the mark over it.
                    if rerun_stem in lib.staged_stems(cfg):
                        console.print(
                            f"{rerun_stem} awaiting approval: socr library --promote {rerun_stem}"
                        )
                    else:
                        console.print(
                            f"[yellow]{rerun_stem}: nothing promotable was staged[/yellow] "
                            f"(the re-run produced no text; the existing copy is untouched). "
                            f"Inspect {cfg.staging_dir / rerun_stem}"
                        )
                else:
                    todo, blocked = lib.pending_pdfs(cfg)
                    for pdf in blocked:
                        console.print(
                            f"[yellow]Skipped {pdf.stem}:[/yellow] "
                            f"{lib.blocked_reason(cfg, pdf.stem)}; use --rerun {pdf.stem}"
                        )
                    if todo:
                        for stem, state, detail in lib.process_new(cfg, make_process(False), todo):
                            if state == lib.INSTALLED:
                                processed.add(stem)
                                if failed(detail):
                                    failures.append(stem)
                            else:
                                failures.append(stem)
                                console.print(
                                    f"[red]{state} {stem}:[/red] {detail} "
                                    "(text/ untouched; leftovers stay in staging)"
                                )
            finally:
                # Reflects what is on disk even after a partial run. A failure
                # here (e.g. an unreadable curated list) aborts loudly.
                summary = lib.refresh_index(cfg, frozenset(processed))
                console.print(
                    f"Index refreshed: {summary['documents']} documents, "
                    f"{len(summary['missing_text'])} missing text, "
                    f"{len(summary['unverified'])} unverified. "
                    f"Tables: {summary['tables']['shipped_text']} as text "
                    f"({summary['tables']['verified_text']} verified), "
                    f"{summary['tables']['withheld']} withheld, over "
                    f"{summary['tables_recorded_documents']} documents with counts, "
                    f"{summary['tables_unknown_documents']} unknown. "
                    f"Run backup-gdrive to push ({cfg.rclone_remote})."
                )
    except lib.LibraryError as e:
        raise click.ClickException(str(e))
    except KeyboardInterrupt:
        console.print("\n[yellow]Cancelled[/yellow]")
        raise click.Abort()
    if failures:
        raise SystemExit(1)


@cli.command()
def engines() -> None:
    """Show available OCR engines and their status."""
    from socr.engines.registry import get_engine, resolve_auto_engine

    console.print("\n[bold]Engines[/bold]\n")

    engine_info = [
        (EngineType.QWEN, "local via Ollama/vLLM or cloud API (Qwen-VL, best open OCR)"),
        (EngineType.GLM, "local via Ollama (0.9B, ~10s/page)"),
        (EngineType.NOUGAT, "local, academic papers"),
        (EngineType.DEEPSEEK, "local via Ollama"),
        (EngineType.MARKER, "local, layout-aware (Surya + Texify)"),
        (EngineType.GEMINI, "cloud, ~$0.021/page measured (CLI)"),
        (EngineType.MISTRAL, "cloud, ~$0.001/page"),
    ]

    for engine_type, desc in engine_info:
        engine = get_engine(engine_type)
        available = engine.is_available()
        status = "[green]+[/green]" if available else "[red]x[/red]"
        console.print(f"  [{status}] {engine_type.value:<12} [dim]{desc}[/dim]")

    # Show what auto would select
    auto_choice = resolve_auto_engine()
    console.print(f"\n  [bold]auto[/bold] would select: [cyan]{auto_choice.value}[/cyan]")


@cli.command()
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


@cli.command("cascade-replay")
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


@cli.command("judge-benchmark")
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


@cli.group()
def benchmark() -> None:
    """Benchmark suite for OCR quality evaluation.

    Commands:
        socr benchmark init        Create benchmark set and extract ground truth
        socr benchmark run         Run engines on benchmark papers
        socr benchmark score       Print results summary table
        socr benchmark calibrate   Calibrate repair routing from data
    """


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


@benchmark.command("run")
@click.option(
    "--benchmark-dir",
    type=click.Path(exists=True, path_type=Path),
    default=Path("benchmark"),
    help="Benchmark directory (default: ./benchmark)",
)
@click.option(
    "-o",
    "--output",
    "output_dir",
    type=click.Path(path_type=Path),
    default=Path("benchmark/results"),
    help="Results output directory (default: ./benchmark/results)",
)
@click.option(
    "--engines",
    "engine_names",
    type=str,
    default=None,
    help="Comma-separated list of engines to run (default: all available)",
)
def benchmark_run(benchmark_dir: Path, output_dir: Path, engine_names: str | None) -> None:
    """Run OCR engines on benchmark papers and score results.

    Loads the benchmark set, runs each selected engine on each paper,
    scores against ground truth, and saves results.

    Example:
        socr benchmark run
        socr benchmark run --engines gemini,deepseek
        socr benchmark run --benchmark-dir ./my-bench -o ./my-results
    """
    from socr.benchmark.dataset import BenchmarkSet
    from socr.benchmark.runner import BenchmarkRunner

    manifest = benchmark_dir / "benchmark.json"
    if not manifest.exists():
        raise click.ClickException(
            f"Benchmark manifest not found: {manifest}\nRun 'socr benchmark init' first."
        )

    bench = BenchmarkSet.load(manifest)
    console.print(f"[bold]Loaded benchmark:[/bold] {len(bench.papers)} papers")

    # Parse engine selection
    engines: list[EngineType] | None = None
    if engine_names:
        try:
            engines = [EngineType(e.strip()) for e in engine_names.split(",")]
        except ValueError as exc:
            raise click.ClickException(f"Unknown engine: {exc}")

    config = PipelineConfig()
    runner = BenchmarkRunner(config)

    console.print("[bold]Running benchmark...[/bold]")
    results = runner.run(bench, output_dir, engines=engines)

    # Save results
    results_path = output_dir / "results.json"
    results.save(results_path)
    console.print(f"\n[bold green]Results saved:[/bold green] {results_path}")

    # Print summary
    _print_results_summary(results)


@benchmark.command("score")
@click.option(
    "--results-file",
    type=click.Path(exists=True, path_type=Path),
    default=Path("benchmark/results/results.json"),
    help="Path to results JSON (default: ./benchmark/results/results.json)",
)
def benchmark_score(results_file: Path) -> None:
    """Print a summary table of benchmark results.

    Loads saved benchmark results and displays WER/CER per engine and paper.

    Example:
        socr benchmark score
        socr benchmark score --results-file ./my-results/results.json
    """
    from socr.benchmark.runner import BenchmarkResults

    results = BenchmarkResults.load(results_file)
    console.print(f"[bold]Loaded results:[/bold] {len(results.runs)} runs")
    _print_results_summary(results)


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


def _print_results_summary(results) -> None:
    """Print a summary table of benchmark results."""
    from rich.table import Table

    by_engine = results.by_engine()

    table = Table(title="Benchmark Results")
    table.add_column("Engine", style="cyan")
    table.add_column("Papers", justify="right")
    table.add_column("Scored", justify="right")
    table.add_column("Avg NES", justify="right")
    table.add_column("Avg WER", justify="right")
    table.add_column("Avg CER", justify="right")
    table.add_column("Avg Time", justify="right")

    for engine_name in sorted(by_engine):
        runs = by_engine[engine_name]
        scored = [r for r in runs if r.score is not None]
        avg_nes = sum(r.score.overall_nes for r in scored) / len(scored) if scored else float("nan")
        avg_wer = sum(r.score.overall_wer for r in scored) / len(scored) if scored else float("nan")
        avg_cer = sum(r.score.overall_cer for r in scored) / len(scored) if scored else float("nan")
        avg_time = sum(r.result.processing_time for r in runs) / len(runs) if runs else 0.0

        table.add_row(
            engine_name,
            str(len(runs)),
            str(len(scored)),
            f"{avg_nes:.3f}" if scored else "N/A",
            f"{avg_wer:.3f}" if scored else "N/A",
            f"{avg_cer:.3f}" if scored else "N/A",
            f"{avg_time:.1f}s",
        )

    console.print(table)

    # Per-paper breakdown
    by_paper = results.by_paper()
    if by_paper:
        paper_table = Table(title="Per-Paper Results")
        paper_table.add_column("Paper", style="cyan")
        paper_table.add_column("Engine", style="green")
        paper_table.add_column("WER", justify="right")
        paper_table.add_column("CER", justify="right")
        paper_table.add_column("Status")

        for paper_name in sorted(by_paper):
            runs = by_paper[paper_name]
            for run in runs:
                if run.score:
                    paper_table.add_row(
                        paper_name,
                        run.engine,
                        f"{run.score.overall_wer:.3f}",
                        f"{run.score.overall_cer:.3f}",
                        "[green]OK[/green]",
                    )
                else:
                    paper_table.add_row(
                        paper_name,
                        run.engine,
                        "N/A",
                        "N/A",
                        f"[red]{run.result.failure_mode.value}[/red]",
                    )

        console.print(paper_table)


@cli.command()
@click.argument("doc_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--pdf",
    "pdf_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Source PDF the document directory was produced from",
)
@click.option(
    "-o",
    "--output",
    type=click.Path(path_type=Path),
    help="Output HTML path (default: <doc_dir>/review.html)",
)
@click.option(
    "--scale",
    type=float,
    default=None,
    help=f"Page render scale (default {review_html.RENDER_SCALE}; higher is sharper and larger)",
)
@click.option(
    "--quality",
    type=int,
    default=None,
    help=f"JPEG quality for page images (default {review_html.JPEG_QUALITY})",
)
def review(
    doc_dir: Path,
    pdf_path: Path,
    output: Path | None,
    scale: float | None,
    quality: int | None,
) -> None:
    """Build a side-by-side page-image/markdown page for hand judgement (GH-220)."""
    out_path = output or (doc_dir / "review.html")

    report = review_html.collect_pages(
        doc_dir,
        pdf_path,
        scale=scale if scale is not None else review_html.RENDER_SCALE,
        quality=quality if quality is not None else review_html.JPEG_QUALITY,
    )
    rendered = review_html.build_review_html(report)
    size = len(rendered.encode("utf-8"))

    if size >= review_html.WRITE_REFUSAL_FLOOR:
        # Never silently drop pages to fit -- a short document would read as a complete one.
        console.print(
            f"[red]Refusing to write:[/red] {size / 1e6:.2f} MB exceeds the "
            f"{review_html.WRITE_REFUSAL_FLOOR / 1e6:.0f} MB write floor "
            f"(host cap {review_html.ARTIFACT_BYTE_CAP / 1e6:.0f} MB).\n"
            f"Lower --scale or --quality and retry; pages are never dropped to fit."
        )
        raise SystemExit(1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")

    console.print(f"\n[bold]Review page[/bold] {out_path}  [dim]({size / 1e6:.2f} MB)[/dim]")
    console.print(f"  document status : [bold]{report.doc_status}[/bold]")
    console.print(f"  pages           : {len(report.pages)}")
    console.print(
        f"  pages with a recorded signal : [bold]{report.suspect_count}[/bold]"
        f"  [dim](of which {report.contradiction_count} also report success)[/dim]"
    )
    if report.untrusted_pages:
        console.print(f"  pages with untrusted tables  : {len(report.untrusted_pages)}")


def main() -> None:
    """Entry point."""
    cli()


if __name__ == "__main__":
    main()
