"""CLI for socr — Multi-Engine Document Processing."""

from pathlib import Path

import click

from socr import preflight as preflight_checks
from socr.cli_benchmark import (  # noqa: F401
    benchmark_binding_coverage,
    benchmark_calibrate,
    benchmark_init,
)
from socr.cli_config import (  # noqa: F401 (re-exports)
    ENGINE_CHOICES,
    PDFShortcutGroup,
    benchmark,
    cli,
    common_options,
    console,
)
from socr.cli_replay import cascade_replay, judge_benchmark, replay  # noqa: F401
from socr.cli_review import review  # noqa: F401
from socr.core.cli_diagnostics import format_timings_summary_line as format_timings_summary_line
from socr.core.config import (
    DEFAULT_GEMINI_MODEL,
    EngineType,
    PipelineConfig,
    retired_d0_table_crop_fields,
)
from socr.preflight import CHECK_NAMES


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
    *,
    no_dual_pass_tables: bool = False,
    no_ocria_table_crops: bool = False,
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
    # Check the loaded config and separate positive/negative flags so
    # `--no-dual-pass-tables` / `--no-ocria-table-crops` can never mask either
    # a YAML/profile file or a positive CLI flag in either order.
    _retired_d0_cfg = retired_d0_table_crop_fields(config)
    _retired_d0_cli: list[str] = []
    if dual_pass_tables is True:
        _retired_d0_cli.append("--dual-pass-tables")
    if auto_patch_tables:
        _retired_d0_cli.append("--auto-patch-tables")
    if ocria_table_crops is True:
        _retired_d0_cli.append("--ocria-table-crops")
    del no_dual_pass_tables, no_ocria_table_crops  # accepted compat no-ops on clean configs
    for _name, _flag, _val in (
        ("ocria_model", "--ocria-model", ocria_model),
        ("ocria_base_url", "--ocria-base-url", ocria_base_url),
        ("ocria_second_reader_model", "--ocria-second-reader-model", ocria_second_reader_model),
        (
            "ocria_second_reader_base_url",
            "--ocria-second-reader-base-url",
            ocria_second_reader_base_url,
        ),
    ):
        if _val is not None and _explicitly_given(_name):
            _retired_d0_cli.append(_flag)
    if _retired_d0_cli or _retired_d0_cfg:
        _bad = ", ".join(dict.fromkeys([*_retired_d0_cli, *_retired_d0_cfg]))
        raise click.UsageError(
            f"{_bad} was retired and is rejected rather than silently ignored "
            "(GH-1468 / W5-01).\n"
            "\n"
            "The Stage-1 inline dual-pass / OCRia table-crop lane has been removed.\n"
            "As an offline Stage-2 alternative on finished document outputs, see "
            "`socr-refinalize-tables`."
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


@cli.command()
@click.argument("pdf_path", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output-dir", type=click.Path(path_type=Path), help="Output directory")
@click.option(
    "--hpc-sequential",
    is_flag=True,
    help=(
        "REMOVED — rejected with an error (GH-517 / 0a-07). HPCPipeline is "
        "disabled; use the standard vLLM-backed agentic pipeline instead "
        "(e.g. --qwen-backend vllm)."
    ),
)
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

    # 0a-07: Fail-closed containment of HPCPipeline / --hpc-sequential / hpc.enabled.
    # Refused before dry-run, model probes, preflight, mkdir, or pipeline construction.
    if hpc_sequential or config.hpc.enabled:
        raise click.UsageError(
            "--hpc-sequential / hpc.enabled is disabled (GH-517 / 0a-07).\n"
            "\n"
            "HPCPipeline is retired/disabled due to silent-loss defects "
            "(it bypassed the agentic page-major verification loop and wrote "
            "unverified outputs).\n"
            "\n"
            "Use the standard vLLM-backed agentic pipeline instead "
            "(for example: 'socr process <PDF> --qwen-backend vllm "
            "--qwen-vllm-url http://127.0.0.1:8000/v1' with 'hpc.enabled: false')."
        )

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

    # UnifiedPipeline is the sole orchestrator: analyze -> agentic -> assemble.
    # --unified is kept as a backwards-compatible no-op.
    if config.primary_engine == EngineType.AUTO:
        from socr.engines.registry import resolve_auto_engine_for_config

        config.primary_engine = resolve_auto_engine_for_config(config)
        if not config.quiet:
            console.print(f"[dim]Auto-selected engine: {config.primary_engine.value}[/dim]")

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
    if config.hpc.enabled:
        raise click.UsageError(
            "hpc.enabled is disabled (GH-517 / 0a-07).\n"
            "\n"
            "HPCPipeline is retired/disabled due to silent-loss defects.\n"
            "\n"
            "Set 'hpc.enabled: false' and use the standard vLLM-backed agentic "
            "pipeline instead (for example: --qwen-backend vllm)."
        )
    if config.primary_engine == EngineType.AUTO:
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
            "hpc.enabled is disabled (GH-517 / 0a-07), and 'socr batch' does not "
            "implement the HPC lane.\n"
            "\n"
            "HPCPipeline is retired/disabled due to silent-loss defects.\n"
            "\n"
            "Set 'hpc.enabled: false' to batch with the standard vLLM-backed "
            "agentic pipeline (for example: --qwen-backend vllm)."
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
        (EngineType.COHERE, "cloud, ~$0.001/page (Parse 5.1)"),
        (EngineType.MISTRAL, "cloud, ~$0.004/page"),
    ]

    for engine_type, desc in engine_info:
        engine = get_engine(engine_type)
        available = engine.is_available()
        status = "[green]+[/green]" if available else "[red]x[/red]"
        console.print(f"  [{status}] {engine_type.value:<12} [dim]{desc}[/dim]")

    # Show what auto would select
    auto_choice = resolve_auto_engine()
    console.print(f"\n  [bold]auto[/bold] would select: [cyan]{auto_choice.value}[/cyan]")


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


@cli.command("spend")
@click.argument("path", type=click.Path(exists=True, path_type=Path))
@click.option("--top", default=10, show_default=True, help="Show top N documents by spend.")
@click.option("--json", "as_json", is_flag=True, help="Output machine-readable JSON.")
def spend_cmd(path: Path, top: int, as_json: bool) -> None:
    """Summarize recorded API spend across a socr output directory or batch tree."""
    import json as _json

    from rich.table import Table

    from socr.spend import summarize_spend

    summary = summarize_spend(path)
    if as_json:
        click.echo(_json.dumps(summary.to_dict(top=top), indent=2))
        return

    console.print(
        f"[bold]socr spend[/bold] ({summary.root}): "
        f"[green]${summary.total_cost_usd:.4f}[/green] across "
        f"{summary.total_docs} doc(s), {summary.total_pages} page(s) "
        f"({summary.paid_docs} paid doc(s), {summary.paid_pages} paid page(s))"
    )
    if summary.unknown_cost_pages:
        console.print(
            f"  [yellow]Warning:[/yellow] {summary.unknown_cost_pages} page(s) had unmetered/unknown cost."
        )

    if summary.by_provider:
        ptable = Table(title="Spend by Provider")
        ptable.add_column("Provider", style="cyan")
        ptable.add_column("USD", justify="right", style="green")
        for prov, usd in sorted(summary.by_provider.items(), key=lambda kv: -kv[1]):
            ptable.add_row(prov, f"${usd:.4f}")
        console.print(ptable)

    paid = [d for d in summary.docs if d.cost_usd > 0.0]
    if paid and top > 0:
        dtable = Table(title=f"Top {min(top, len(paid))} Documents by Spend")
        dtable.add_column("Document", style="cyan")
        dtable.add_column("Pages", justify="right")
        dtable.add_column("Paid pp", justify="right")
        dtable.add_column("USD", justify="right", style="green")
        for d in sorted(paid, key=lambda x: (-x.cost_usd, x.name))[:top]:
            dtable.add_row(d.name, str(d.pages), str(d.paid_pages), f"${d.cost_usd:.4f}")
        console.print(dtable)


def main() -> None:
    """Entry point."""
    cli()


if __name__ == "__main__":
    main()
