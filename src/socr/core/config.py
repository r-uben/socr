"""Configuration for socr v1.0."""

import dataclasses
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from socr.core.ollama_utils import DEFAULT_PROBE_TIMEOUT_SEC

# The one place the default Gemini model is named. It was a literal in four modules and went
# stale there ("gemini-3-flash-preview" while gemini-3.8-flash was current); override per run
# with --gemini-model. #1343: Gemini 4 Hydrogen (API name confirmed by GET /v1beta/models on
# 2026-11-14) read 100 random hard Fed pages with 391 numbers missing against the text layer,
# versus 919 for Gemini 3.8 Flash and 1781 for local qwen3-vl-30b.
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

# Gemini models socr used to default to. ``profile_by_model`` still prices a run recorded
# under one of them as the metered Gemini rung, not as free.
RETIRED_GEMINI_MODELS: tuple[str, ...] = ("gemini-3-flash-preview", "gemini-3.8-flash")


class EngineType(str, Enum):
    """Available OCR engines.

    Each value (except AUTO and HPC-only types) maps 1:1 to a sibling
    CLI tool at ../ocr/{name}-ocr-cli.
    """

    AUTO = "auto"  # Auto-detect best available engine
    NOUGAT = "nougat"
    DEEPSEEK = "deepseek"
    MISTRAL = "mistral"
    GEMINI = "gemini"
    MARKER = "marker"
    GEMMA = "gemma"  # Gemma vision via Ollama Cloud (distinct ladder rung from Qwen)
    GLM = "glm"  # GLM-OCR via Ollama or transformers (local)
    QWEN = "qwen"  # Qwen-VL via ollama/vllm/cloud API (local-or-cloud, best open OCR)
    # HPC-only types (not backed by sibling CLIs — use vLLM HTTP API directly)
    DEEPSEEK_VLLM = "deepseek-vllm"
    VLLM = "vllm"


# Default engine priority: local free -> cheap cloud -> expensive cloud.
# Qwen-VL leads the local tier: on socOCRbench it scores ~0.47-0.58 vs GLM 0.37 and
# DeepSeek 0.09, so it is the local model worth trying first.
ENGINE_PRIORITY: dict[EngineType, int] = {
    EngineType.QWEN: 0,
    EngineType.MARKER: 1,
    EngineType.GEMMA: 2,
    EngineType.GLM: 3,
    EngineType.NOUGAT: 4,
    EngineType.DEEPSEEK: 5,
    EngineType.GEMINI: 6,
    EngineType.MISTRAL: 7,
    EngineType.DEEPSEEK_VLLM: 8,
    EngineType.VLLM: 9,
}

# Auto-selection order: try CLI engines until one is available.
# Local-first -> paid cloud edge case. Qwen leads: its default is the local
# qwen3-vl:30b-a3b-instruct (free). The 0.57 quality / ~49s-per-page figures
# that used to justify it were measured on qwen3.5:cloud, which Ollama Cloud
# retired on 2026-09-25 (GH-905); they are historical, not a claim about the
# local model. Gemini is the quality escalation when
# Qwen is unavailable. DeepSeek-OCR (~0.085 socOCRbench), Mistral (worse AND
# ~5x pricier than Gemini), and Nougat (GH-637: produced nothing on any table
# page in the 2026-09-06 ECB defect census, matching D1's auto_eligible=False
# ruling in providers.py) are deliberately OUT of the auto path; reach them
# only via an explicit --primary. Empirics in [[reference-sococrbench]].
AUTO_ENGINE_ORDER: list[EngineType] = [
    EngineType.QWEN,  # local qwen3-vl:30b-a3b-instruct — free; native PDF-free per-page
    EngineType.MARKER,  # Local, layout-aware
    EngineType.GEMMA,  # Ollama Cloud Gemma — free tier before paid Gemini
    EngineType.GEMINI,  # Best quality, paid — last resort
    EngineType.GLM,  # Local, small model, fast
]

# GH-353 table judge ladder — CLI₁ (ollama-cloud glm-5.3-flash) per-call wall-clock
# budget. NOT a made-up round number: the GH-356 bake-off
# (docs/log/2026-08-30_gh356-bakeoff.md) measured glm-5.3-flash exceed a 300 s cap on
# a dense grid (NS p42) and still land the *correct* verdict on retry at a 590 s cap.
# The bake-off's explicit follow-up is "timeout >= 600 s or streaming with progress
# detection" — this is that floor. A rung timeout is escalate-as-substitute (¬S1),
# never a reject, per the GH-353 design (docs/log/2026-08-30_table-judge-ladder.md).
TABLE_JUDGE_TIMEOUT_SEC_DEFAULT: float = 600.0

# Page-judge VLM call budget (``OllamaVisionJudge`` / ``VLLMVisionJudge``). Kept in
# sync with ``DEFAULT_JUDGE_TIMEOUT_SEC`` in ``judge/ollama_judge.py``.
PAGE_JUDGE_TIMEOUT_SEC_DEFAULT: float = DEFAULT_PROBE_TIMEOUT_SEC
JUDGE_TIMEOUT_ENV_VAR = "SOCR_JUDGE_TIMEOUT"

# P1 blind-cell ADJUDICATOR model, served over the same ollama ``/api/chat``
# transport as reader rung 1. Named, not inlined, because it is a measured
# choice and not a preference: the 2026-09-03 live image-transport probe put a
# synthetic crop whose target cell reads ``0.058`` in front of three paths --
# ``cursor-agent -p --model kimi-k3-max`` answered ``0.92`` (it never received
# the image), while ollama-hosted ``kimi-k2.6:cloud`` and ``glm-5.3-flash:cloud``
# both answered ``0.058``. Kimi is the adjudicator because it is a different
# VENDOR (Moonshot) from reader rung 1 (Zhipu) and reader rung 2 (Google), which
# is where the independence the ruling asks for actually lives; the transport is
# shared because it is the one proven to carry pixels.
TABLE_JUDGE_ADJUDICATOR_MODEL_DEFAULT: str = "kimi-k2.6:cloud"


@dataclass
class HPCConfig:
    """HPC-specific configuration (vLLM direct API, not CLI-based).

    HPC sequential mode uses vLLM HTTP API directly for per-page OCR,
    with Nougat for LaTeX and optional Gemini cloud fallback.
    """

    enabled: bool = False
    #: GH-536: defaults TRUE because sequential loading is the only HPC mode
    #: there is -- `HPCPipeline` implements nothing else, and GH-517 established
    #: that nothing reads this field to select anything.
    #:
    #: With the old `False` default, a bare `hpc: {enabled: true}` was REFUSED by
    #: the GH-517 guard, which was meant for someone explicitly asking for a mode
    #: that does not exist. Omitted and explicit-false are indistinguishable
    #: after `from_file`, so the default is what separates them: True means an
    #: omitted key takes the only mode, and `sequential: false` can only be
    #: someone who typed it.
    sequential: bool = True
    vllm_url: str = ""
    vllm_port: int = 8000
    ocr_model: str = "deepseek-ai/DeepSeek-OCR"
    vision_model: str = "Qwen/Qwen2-VL-7B-Instruct"
    use_nougat: bool = True
    manage_server: bool = True
    gpu_memory_utilization: float = 0.9
    max_model_len: int = 8192
    server_startup_timeout: int = 180
    audit_enabled: bool = True
    cloud_fallback: bool = True
    use_llm_reconciler: bool = False
    reconciler_model: str = ""
    render_dpi: int = 200
    parallel_pages: int = 1

    def __post_init__(self) -> None:
        if not self.vllm_url:
            self.vllm_url = os.environ.get("VLLM_BASE_URL", f"http://localhost:{self.vllm_port}/v1")


# Fields of PipelineConfig that ``from_file`` restores with bespoke logic
# (enums, lists of enums, Path). Everything else is restored generically from
# ``dataclasses.fields``, so a newly added field persists by default instead of
# having to be opted in to a hand-maintained name list (#240). Keep this set in
# sync with the explicit blocks in ``PipelineConfig.from_file``.
_FROM_FILE_EXPLICIT_FIELDS: frozenset[str] = frozenset(
    {
        "primary_engine",
        "local_engine",
        "fallback_chain",
        "figures_engine",
        "enabled_engines",
        "output_dir",
        "hpc",
    }
)

# Keys accepted in YAML that are not PipelineConfig fields (legacy aliases).
_FROM_FILE_LEGACY_KEYS: frozenset[str] = frozenset({"fallback_engine"})

# Fields DELETED from PipelineConfig, mapped to why. A stale config file naming one
# would otherwise hit the generic "unrecognised key" error, which says a typo was
# made rather than that the setting is gone -- so each gets its own explanation.
_FROM_FILE_REMOVED_FIELDS: dict[str, str] = {
    "audit_enabled": (
        "the quality audit is not a removable stage and this field had no consumer "
        "(GH-139). In agentic mode -- the default -- the judge IS the routing "
        "algorithm: escalation happens because a judge rejected a rung, so with no "
        "gate there is no accept/escalate signal for the ladder to act on. The "
        "legacy branches that once honoured it were removed in #298. Remove the "
        "key; to reduce model spend use strict_local, max_cost_per_page or "
        "cost_budget"
    ),
}


#: GH-905: default model for corrupt-font equation-crop recovery
#: (``PipelineConfig.math_model``): the validated local instruct VLM, the same
#: one ``clean_equation_model`` and ``socr.math.recover.DEFAULT_MODEL`` use.
DEFAULT_MATH_MODEL = "qwen3-vl:30b-a3b-instruct"


@dataclass
class PipelineConfig:
    """Single configuration for the socr pipeline.

    Replaces the previous 8+ nested dataclasses (AgentConfig, EngineConfig,
    NougatConfig, DeepSeekConfig, MistralConfig, GeminiConfig, VLLMConfig,
    DeepSeekVLLMConfig, AuditConfig).
    """

    # --- Engine routing ---
    primary_engine: EngineType = EngineType.AUTO
    local_engine: EngineType = EngineType.AUTO  # Cheap local engine for easy pages
    fallback_chain: list[EngineType] = field(default_factory=lambda: [EngineType.GEMINI])
    figures_engine: EngineType = EngineType.GEMINI
    enabled_engines: list[EngineType] = field(default_factory=lambda: list(EngineType))

    # --- Native-first + tiered routing ---
    native_first: bool = True  # Use native text for born-digital prose
    tiered: bool = True  # Route easy pages to local engine, hard pages to primary
    # ``native_only`` is the positive counterpart of ``--no-native-first``.
    # When True, clean born-digital pages (including those with
    # ``needs_ocr_enhancement``) are NEVER sent to OCR — the native text layer is
    # trusted as-is. Genuine scans (``is_born_digital=False``) still route to OCR
    # as normal, and figure extraction can still run without forcing whole-page OCR.
    #
    # Policy interaction:
    #   --native-only   native_first=True, native_only=True   → trust all BD pages
    #   (default)       native_first=True, native_only=False  → trust clean BD; OCR enhance
    #   --no-native-first native_first=False, native_only=*   → OCR all pages
    #
    # Setting both ``--native-only`` and ``--no-native-first`` is incoherent; the
    # CLI warns and ``--no-native-first`` wins (everything goes to OCR).
    native_only: bool = False
    # #1050: model-free ink-vs-visible-text-layer check on trusted-native pages.
    # Default on: a flagged page never ships plain SUCCESS. ``--no-text-coverage``
    # turns it off (tests pin the on/off difference).
    check_text_coverage: bool = True
    # Default-on per-cell native binding check (``tables.native_cell_check``) runs
    # on every born-digital table page and records ``native_cell_binding`` plus
    # ``native_cell_check_*`` audit events. By default the check is **advisory
    # only**: it never demotes a page, adds marks, or blocks credentials.
    # ``--native-cell-gating`` restores fail-closed demotion (WARNING /
    # ``TABLE_UNVERIFIED`` / visible mark) on CONTRADICTED, AMBIGUOUS, or skip.
    # Not recommended for French budget PDFs (RESF / PLFSS) until the binding
    # redesign lands; advisory mode is the intended default there.
    native_cell_gating: bool = False

    # --- Math recovery (font-corrupted equations, default ON) ---
    # When a born-digital page's prose is clean but its math is font-map corrupted
    # ('=' -> '¼', '(' -> 'ð'), keep the native prose and image-OCR only the
    # equation regions to LaTeX. Needs a local/cloud vision model (Ollama) to
    # RESOLVE a region into replacement LaTeX; a detected but UNRESOLVED region
    # (no provider, or a rejected candidate) keeps the native slice untouched
    # and only ADDS a retained crop plus an explicit unresolved marker next to
    # it (see splice_math, GH-271) -- it never deletes the corrupted glyphs.
    # Only a RESOLVED region replaces its native slice.
    #
    # Owner ruling 2026-09-04, recorded in
    # docs/log/2026-09-04_corrupt-math-lane-default-on.md (measurement:
    # docs/log/2026-09-03_p6-native-fallback-by-trigger.md): the
    # region-recovery lane ships by default. Kill switch:
    # ``--no-recover-corrupt-math``.
    recover_corrupt_math: bool = True
    # GH-905: local by default. The former default, qwen3.5:cloud (Ollama Cloud),
    # was retired on 2026-09-25 (every call 410 Gone), so every recovery attempt
    # failed. qwen3-vl:30b-a3b-instruct is free, needs no egress, and produced
    # flawless LaTeX in the June 2026 local OCR benchmark. Override with
    # --math-model for another model; a name containing "cloud" is treated as a
    # remote model and gated by --strict-local / --max-cost-per-page.
    math_model: str = DEFAULT_MATH_MODEL

    # --- GH-36a: Display-equation region detection (model-free) ---
    # Detect display-equation regions on born-digital pages using PyMuPDF
    # geometry (math-font spans + centring).  Saves crop PNGs and records
    # provenance; does NOT call a model or splice LaTeX (that is GH-36b).
    # Default-off: the throughput cost must be measured (see GH-36a AC5)
    # before making this default-on, and the GH-36b engine/validation gate
    # must land before any replacement/splicing occurs.
    detect_equations: bool = False

    # --- GH-36b: Clean-equation → LaTeX via local VLM + 1A structural gate ---
    # Reads each detected equation crop (from detect_equations above) with the
    # local qwen3-vl:30b-a3b-instruct VLM, validates the output structurally
    # with pylatexenc (1A gate, offline, deterministic), and attaches
    # 1A-validated LaTeX ADJACENTLY to the inlined crop PNG (1C non-destructive
    # sidecar policy).  Bad/hallucinated LaTeX never replaces native text or the
    # crop — the crop is always retained as the visual ground truth.
    #
    # Default-OFF: the default-on decision awaits real-corpus throughput
    # measurement (per consilium 20260615T210537Z-6621 and GH-36b AC).
    # Requires detect_equations=True to have any effect (no detected regions,
    # no engine calls).
    recover_clean_equations: bool = False
    # Model for the clean-equation crop→LaTeX engine call (GH-36b only).
    # MUST default to the validated local instruct VLM — NEVER to a cloud
    # model — per consilium 20260615T210537Z-6621 (local-first mandate).
    # Both this and ``math_model`` (corrupt-font path) now default to the same
    # local model (GH-905); they stay separate fields so each lane can be
    # overridden independently.
    # Override with --clean-equation-model for a different local model or an
    # explicit cloud opt-in.  Never use ":8b" (wrong model tier) or ":30b"
    # (thinking/non-instruct, runs away on dense regions).
    clean_equation_model: str = "qwen3-vl:30b-a3b-instruct"

    # --- P4-R: agentic equation-region lane (default ON) ---
    # Takes a table-free born-digital page carrying the equation signal OUT of
    # the free trusted-native bypass in AGENTIC mode, so its mathematics is read
    # by a model instead of shipping whatever PyMuPDF flattened it into.
    #
    # Trigger: ``has_equations`` AS DETECTED — no threshold, no new signal.  The
    # rate this costs was measured before the widening shipped
    # (docs/log/2026-09-02_p4m-trigger-rates.md: 36% of today's free lane).
    #
    # The lane is ADVISORY and REGION-SCOPED: the model's reading NEVER replaces
    # whole-page native prose.  Each display-equation region is cropped, read,
    # gated (1A syntax + a one-way numeric-presence REJECTION guard) and, if it
    # survives, attached in place beside the untouched native slice.  A page with
    # no region, no provider, a refused model or a rejected reading ships its
    # native prose as SUCCESS, exactly as it does with this flag off.
    #
    # Separate from the legacy GH-36a/36b opt-in above (``detect_equations`` /
    # ``recover_clean_equations``), which stays default-off and unchanged.
    # Kill switch: ``--no-equation-region-lane``.
    equation_region_lane: bool = True

    # --- Processing ---
    # ``Path("output")`` is the LEGACY SENTINEL meaning "unset". The canon
    # default output root is ``<input-parent>/ocr/`` (resolved per-input via the
    # contract's ``resolve_output_root`` in UnifiedPipeline._resolve_output_root);
    # this default never becomes a literal ``output/`` directory unless a user
    # explicitly sets it. A user-set value (incl. -o) is honored verbatim.
    output_dir: Path = field(default_factory=lambda: Path("output"))
    timeout: int = 1800  # Single timeout for all engine subprocesses
    chunk_threshold: int = 30  # Chunk PDFs longer than this many pages
    chunk_size: int = 20  # Pages per chunk
    render_dpi: int = 300  # DPI for page rendering; 300 resolves small table digits/parens
    #   (200 misreads e.g. "(0.001)" as "(0.007)"); override per-run with --dpi.
    workers: int = 1  # Concurrent workers (passed to CLI --workers flag)
    save_figures: bool = False
    # ``describe_figures`` is a separate opt-in from ``save_figures``.
    # ``--save-figures`` extracts PNGs and appends image-ref markdown only;
    # ``--describe-figures`` additionally calls the VLM caption engine.
    # Keeping them apart lets the operator archive clean deterministic PNGs
    # without coupling the run to non-authoritative model prose.
    describe_figures: bool = False
    # Number-free descriptions of genuine figure CROPS (chart regions, extracted figures),
    # ON by default. Optional enrichment: model-written, validated to contain no digit or
    # spelled number, dropped (never shipped) when the validator fails twice. Never
    # touches page status, table counts or audit_passed. Off under ``native_only``
    # regardless of this field. ``--no-figure-descriptions`` disables it.
    describe_figure_crops: bool = True
    figures_max_total: int = 25
    figures_max_per_page: int = 3

    # --- Audit ---
    # GH-139: `audit_enabled` was DELETED here. #298 removed every gate that read
    # it, leaving a field that changed nothing but still hashed into the run
    # fingerprint. `--no-audit` (its CLI setter) is now rejected in cli.py, and a
    # config file naming it gets an explanation via ``_FROM_FILE_REMOVED_FIELDS``.
    # ``HPCConfig.audit_enabled`` is a DIFFERENT field and is still live.
    audit_min_words: int = 40
    # VLM judge on HARD pages (tables/equations): a vision model checks the OCR
    # against the page image to catch SEMANTIC corruption the heuristics can't —
    # flipped signs, wrong digits (0.001->0.007), swapped columns. Rejected pages
    # re-route through repair. No-ops if no vision judge model is available.
    judge_hard_pages: bool = True
    # Dual-pass table extraction: True enables a crop reread only when the shared
    # table-verification/routing escalation signal fires. It crops each precisely
    # located table (ruled or booktabs), re-reads it with the judge VLM, and
    # reconciles against the whole-page OCR. No-ops if no vision model is
    # available. Reuses the judge model ladder.
    # GH-96: re-read a table page with a cloud engine when its emitted table
    # disagrees with the page's own native text layer, and keep the result only if
    # hierarchy-aware exactness measurably improves. Automatic wherever a cloud rung
    # is already in the ladder — `--strict-local` and `--max-cost-per-page` continue
    # to suppress it by tier and cost, because the provider is chosen from the
    # already-filtered ladder rather than named.
    escalate_ambiguous_tables: bool = True

    # Wall-clock budget for one escalation call. A cloud OCR CLI was observed
    # wedged mid-request for 97 minutes with no timeout of its own; escalation runs
    # inline in the page-major loop, so an unbounded call stalls the whole document.
    escalation_timeout_sec: float = 120.0

    # Retired Stage-1 inline dual-pass table-crop lane (GH-1468 / W5-01).
    # Fields remain default-off on PipelineConfig for backwards compatibility
    # with callers constructing PipelineConfig(dual_pass_tables=False); enabling
    # any of them fails closed in CLI build_config and UnifiedPipeline.__init__.
    # See ``socr-refinalize-tables`` for an offline Stage-2 table-re-extraction alternative.
    dual_pass_tables: bool = False
    auto_patch_tables: bool = False
    ocria_table_crops: bool = False
    ocria_model: str = ""
    ocria_base_url: str = ""
    ocria_second_reader_model: str = ""
    ocria_second_reader_base_url: str = ""

    # --- Agentic cost-aware routing ---
    # Agentic is the ONLY mode: per-page cheapest-first routing with judge-gated
    # escalation. R174b deleted the deterministic backbone -> audit -> repair
    # pipeline and the --legacy-routing flag that reached it; this field is kept
    # only because the run fingerprint and a small number of call sites read it.
    agentic: bool = True  # per-page: try cheapest provider, judge escalates
    strict_local: bool = False  # if True, agentic ladder uses only local/free rungs
    judge_backend: str = "auto"  # "auto" | "vlm" | "heuristic"
    judge_model: str = ""  # VLM model for the judge (e.g. qwen3.8:27b); "" = default
    # GH-873: the judge's own vLLM pair, mirroring qwen_vllm_url/qwen_vllm_model.
    # Without these the ONLY VLM judge is Ollama-backed, so a box serving the
    # vision model through vLLM and running no Ollama daemon (the HPC nodes)
    # can never resolve a judge and silently degrades to heuristics. An empty
    # url means "not configured"; the Ollama candidate ladder is then used as
    # before. Setting the url is an operator naming a specific server, so it is
    # honoured under --strict-local exactly as --qwen-vllm-url is.
    judge_vllm_url: str = ""  # OpenAI-compatible base URL, e.g. http://127.0.0.1:8000/v1
    judge_vllm_model: str = ""  # served model id, e.g. Qwen/Qwen3-VL-30B-A3B-Instruct
    # One page-judge vision call (killable + httpx). CLI ``--judge-timeout`` and
    # ``SOCR_JUDGE_TIMEOUT`` override a YAML value; see ``apply_judge_timeout_env``.
    judge_timeout_sec: float = PAGE_JUDGE_TIMEOUT_SEC_DEFAULT
    max_cost_per_page: float = 0.0  # 0 = no per-page price cap
    # True when the user passed --max-cost-per-page explicitly (including 0).
    # GH-154: the bare float can't distinguish "the user typed 0" from "the
    # flag was never given" (both leave max_cost_per_page == 0.0, the same
    # value the rest of the codebase treats as "no cap"). This flag lets
    # provider_ladder's zero_cap_pinned kwarg give an EXPLICIT zero its own
    # meaning -- exclude cloud-tier rungs regardless of price -- without
    # touching the "0 = no cap" default every other caller relies on.
    max_cost_per_page_pinned: bool = False
    cost_budget: float = 0.0  # 0 = unlimited total budget per document
    # Hard cap on Gemini OCR pages per public run (``process`` or one ``process_batch``).
    # ``None`` = unlimited (default). ``0`` = no Gemini pages. Counts each page image
    # sent to the Gemini engine rung, across every document in a batch.
    max_paid_pages: int | None = None
    max_paid_pages_pinned: bool = False
    write_manifest: bool = False  # write reproducibility manifest + blob cache
    # Agentic loop: after every page has run once, run each page that FAILED (its
    # output is an ERROR page: no usable reading, or the fail-closed marker) once
    # more within the same run and document, ladder reversed, and record the retry
    # on the page. Off by default. Deliberately not in the run fingerprint: it never
    # changes a page that succeeded, and the resume gate re-runs every failed page
    # except a table content terminal (rejected / withheld), which it keeps as it is.
    retry_failed_pages: bool = False

    # --- GH-353: table judge ladder ---
    # Two-rung table-page acceptance gate: CLI1 (ollama-cloud vision judge) -> CLI2
    # (gemini CLI) -> terminal disposition. Design:
    # docs/log/2026-08-30_table-judge-ladder.md; CLI1 seat decided by the GH-356
    # bake-off (docs/log/2026-08-30_gh356-bakeoff.md).
    #
    # P1, owner ruling Q3 (2026-09-03,
    # docs/log/2026-09-02_gh359-ladder-terminals-design.md): default ON, and
    # FAIL-CLOSED. The contract this changes is deliberate and is the point:
    # a table socr cannot verify never ships SUCCESS. On a machine with no
    # reachable rung every table page ships UNVERIFIED, which is a labelled,
    # recoverable outcome -- the alternative, shipping unwitnessed tables as
    # clean, is the bug being fixed. The CLI prints a startup line naming the
    # cause and the opt-out (``--no-table-judge-ladder``) when no reader rung
    # is reachable, and another when ``strict_local`` makes every rung
    # unreachable by configuration.
    table_judge_ladder: bool = True
    # CLI1 rung: ollama-cloud vision judge model. glm-5.3-flash:cloud won the
    # GH-356 bake-off outright (every verdict + code correct across all three
    # rounds, including the GH-273 binding-shift case two other candidates missed).
    table_judge_rung1_model: str = "glm-5.3-flash:cloud"
    # CLI1 rung: ollama host/endpoint the judge POSTs `/api/chat` to. None resolves
    # like ``ollama_host`` above (OLLAMA_HOST env var, then the localhost default)
    # rather than hardcoding localhost, which would misfire on any non-default
    # ollama deployment.
    table_judge_rung1_host: str | None = None
    # CLI2 rung: subprocess binary name/path for the gemini-family CLI invoker
    # (A3). Default is ``agy`` (Antigravity CLI), not ``gemini`` — the pre-merge
    # B1 live smoke (2026-08-30) found the bare `gemini` binary can no longer
    # authenticate headlessly on this machine ("Gemini Code Assist for
    # individuals" free tier retired; Google's own IneligibleTierError message
    # says to migrate to Antigravity). `agy` reaches the same model family
    # through a live, working headless surface (smoke: schema-perfect,
    # unfenced JSON, all six decoy defects caught — transcript referenced in
    # docs/log/2026-08-30_gh353-ticket-a3.md). A missing binary is still a
    # normal ¬S1 substitution, not a config error, whichever binary is
    # configured.
    table_judge_rung2_binary: str = "agy"
    # Per-call wall-clock budget for EITHER rung (see TABLE_JUDGE_TIMEOUT_SEC_DEFAULT
    # for the bake-off measurement behind the default). A timeout is ¬S1
    # (escalate-as-substitute to the next rung / terminal), never treated as a
    # judge FAIL.
    #
    # Interaction with --strict-local: strict_local forbids cloud egress, and BOTH
    # ladder rungs are cloud (ollama-cloud, gemini CLI). So
    # ``strict_local and table_judge_ladder`` makes every rung unavailable before
    # the first call — the gate (TICKET-B1) must fail-open each table page to
    # UNVERIFIED (never a silent PASS, never an exception) rather than call out.
    # This field only documents the interaction; TICKET-B1 implements the gate.
    table_judge_timeout_sec: float = TABLE_JUDGE_TIMEOUT_SEC_DEFAULT
    # GH-974: TOTAL wall-clock budget for one page's table ladder (rung calls,
    # adjudicator and cell transcription, across all of the page's tables).
    # ``None`` derives it: ``table_judge_timeout_sec`` x (reader rungs + 1), i.e.
    # one worst-case call per ladder stage (each reader rung, plus the
    # adjudicator/transcriber stage). Once spent, remaining calls are skipped and
    # the page ends UNVERIFIED with a ``table_ladder_budget_exhausted`` event.
    table_judge_page_budget_sec: float | None = None
    # #1013: how many times, per page per run, the page judge is asked about a model
    # candidate it TIMED OUT on in a previous run, before the page is re-routed. One
    # retry by default: a timeout is a missing verdict, and the judge that timed out
    # is the one most likely still wedged, so more attempts mostly burn the deadline.
    # 0 disables the step (the page is re-OCRed, as before #1013). Only an ACCEPTING
    # verdict ships the candidate; a rejection or another timeout runs the normal
    # ladder. Deliberately not in the run fingerprint: it changes no byte on a page
    # that has no kept candidate, and the kept candidate is checked against the
    # fingerprint itself. Consequence: changing this value alone does NOT invalidate
    # cached results. Only an ACCEPT by the same VLM judge that timed out ships.
    rejudge_attempts: int = 1

    # --- P1 (owner rulings Q1/Q2, docs/log/2026-09-02_gh359-ladder-terminals-design.md):
    # the blind cell-transcription ADJUDICATOR. Not a third reader rung: it never
    # produces a PASS/FAIL verdict and never enters ``run_table_ladder``. It is
    # asked one question only -- "what token is in these cells?" -- from the crop
    # alone, and the gate compares its answer to the extraction.
    #
    # Independence is by MODEL and VENDOR, not by transport (cold review round 1,
    # finding 4). It reaches ``TABLE_JUDGE_ADJUDICATOR_MODEL_DEFAULT`` through the
    # SAME ollama ``/api/chat`` path reader rung 1 uses, because that path is the
    # one proven to put the crop's pixels in front of the model: a live probe on
    # a synthetic crop reading 0.058 had ``cursor-agent -p --model kimi-k3-max``
    # answer 0.92 (blind), while ollama-hosted ``kimi-k2.6:cloud`` and
    # ``glm-5.3-flash:cloud`` both answered 0.058. A model that never saw the
    # image can still emit a schema-valid guessable token and clear a table.
    table_judge_adjudicator_model: str = TABLE_JUDGE_ADJUDICATOR_MODEL_DEFAULT
    # Ollama host for the adjudicator. Its own field rather than rung 1's, so a
    # deployment can serve the adjudicator's model from a different endpoint.
    # None resolves like ``ollama_host`` (OLLAMA_HOST, then the localhost default).
    table_judge_adjudicator_host: str | None = None
    # Known cost of one adjudicator call. Subscription-backed, so the honest
    # default is a KNOWN zero -- never None, which would mean "unmetered" and
    # silently poison ``DocumentState.total_cost`` for every downstream budget
    # decision. Validated at load: a NEGATIVE rate would CREATE budget on every
    # call and let later paid calls slip past a cap the user set (cold review
    # round 1, finding 9).
    table_judge_adjudicator_cost_per_call_usd: float = 0.0

    # --- Batch flags ---
    reprocess: bool = False
    dry_run: bool = False
    quiet: bool = False
    verbose: bool = False

    # --- HPC ---
    hpc: HPCConfig = field(default_factory=HPCConfig)

    # --- Engine-specific overrides (flat) ---
    # These map 1:1 to CLI flags on the sibling *-ocr-cli tools.
    deepseek_backend: str = "ollama"  # "ollama" or "vllm"
    deepseek_task: str = "convert"  # "convert", "ocr", "layout", "extract", "parse"
    deepseek_vllm_url: str = "http://localhost:8000/v1"
    glm_backend: str = "ollama"  # "ollama", "transformers", or "vllm"
    glm_task: str = "text"  # "text", "formula", "table", "figure"
    qwen_backend: str = "auto"  # "auto", "ollama", "vllm", or "api"
    # HF model id served by vLLM/SGLang for the agentic VLM crop path when
    # qwen_backend == "vllm" (HPC: Ollama is forbidden on server GPUs). The HF
    # equivalent of the local ollama tag qwen3-vl:30b-a3b-instruct.
    qwen_vllm_model: str = "Qwen/Qwen3-VL-30B-A3B-Instruct"
    # OpenAI-compatible base URL of the vLLM server for the agentic VLM path.
    qwen_vllm_url: str = "http://localhost:8000/v1"
    # GH-222: base URL of the Ollama daemon the cascade-halt liveness probe should
    # ask about. ``None`` means "resolve it" — the OLLAMA_HOST environment
    # variable, then the localhost default — rather than "assume localhost", which
    # made the probe indict a healthy machine on every non-Ollama deployment.
    ollama_host: str | None = None
    # Default sentinel: empty string means "not user-pinned; let the engine resolver pick
    # the right model for the resolved backend." When qwen_model_pinned is True the value
    # is an explicit user override and must reach qwen-ocr unchanged.
    # Local/auto-local resolution always uses the validated instruct MoE
    # (qwen3-vl:30b-a3b-instruct); cloud or vllm/api paths keep their own defaults.
    qwen_model: str = ""
    # True when the user passed --qwen-model explicitly. The resolver honours this flag
    # to avoid rewriting a deliberate model pin (e.g. a ``:cloud`` tag for cloud-only runs).
    qwen_model_pinned: bool = False
    nougat_model: str = "0.1.0-base"
    marker_device: str = "auto"
    #: When True, marker-ocr runs with ``--force-ocr`` (required on scans with a
    #: stale text layer — see issue #1243).
    marker_force_ocr: bool = True
    #: Ollama Cloud Gemma vision model for the dedicated ``gemma`` ladder rung
    #: (on by default before paid Gemini). Override with ``--gemma-cloud-model``;
    #: must be a reachable Ollama ``:cloud`` tag (local tags are rejected).
    gemma_cloud_model: str = "gemma4:31b-cloud"
    #: Send page images to Ollama Cloud on the Gemma ladder rung (disable with
    #: ``--no-gemma-cloud`` or ``enable_gemma_cloud: false`` in config).
    enable_gemma_cloud: bool = True
    gemma_cloud_model_pinned: bool = False
    gemma_crop_dpi: int = 300
    gemma_max_output_tokens: int = 4096
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_task: str = "convert"  # "convert", "extract", "table", "describe_figure"
    mistral_model: str = "mistral-ocr-latest"

    # --- #635 Stage 1: chart-count acceptance hook ---
    # A callable ``(survey_key, horizon, {series name: {bin label: count}})``
    # -> ``"accept"`` / ``"reject"`` / ``"no_opinion"``. It is the ONLY place an
    # expected total can enter: this codebase holds none, for any survey, series
    # or horizon, because a universal "sixteen participants" rule would reject
    # valid panels (a longer-run horizon and an absent series are both normal)
    # and would silently bless a wrong reading whose errors happen to cancel.
    # ``survey_key`` is the source document's stem and ``horizon`` the panel's
    # own printed heading, so a caller keys its totals on what the page says.
    # Without a hook every derivation is published labelled UNVERIFIED.
    #
    # RESUME LIMIT, stated rather than implied: the run fingerprint records this
    # hook by IDENTITY (``module.qualname``, empty when absent), so adding a
    # hook, removing it, or swapping one for another reprocesses pages that were
    # already terminal. Editing the hook's LOGIC without renaming it is NOT
    # detected -- the fingerprint cannot see a function body -- and a resumed run
    # will keep whatever verdict the previous logic produced. Rename the hook
    # when its rules change. The same limit bites harder on a shape callers
    # reach for naturally: two hooks built by one factory both carry the
    # qualname ``make.<locals>.hook``, so a caller that constructs its hooks
    # that way gets no discrimination at all -- give each rule set its own
    # named function, or its own factory.
    chart_constraint_hook: Callable[[str, str, dict], str] | None = None

    #: #1050 step 2: read each uncovered region's crop with the local vision
    #: model and place the words (marked) in the page. Off leaves step 1's
    #: picture-and-mark behaviour exactly as it was.
    #:
    #: APPENDED, never inserted (round 6, cubic): this is a dataclass, so a
    #: field added in the middle shifts every positional binding after it and
    #: silently rebinds any caller that builds the config positionally.
    recover_uncovered_text: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)
        # One env var drives both vLLM paths: when VLLM_BASE_URL is set (the gate
        # the qwen-ocr whole-page CLI uses) and the crop URL is still the default,
        # adopt it so the crop reader and whole-page OCR hit the same server.
        _vllm_env = os.environ.get("VLLM_BASE_URL")
        if _vllm_env and self.qwen_vllm_url == "http://localhost:8000/v1":
            self.qwen_vllm_url = _vllm_env
        self.validate_costs()

    def apply_judge_timeout_env(self) -> None:
        """Set ``judge_timeout_sec`` from ``SOCR_JUDGE_TIMEOUT`` when present.

        Precedence vs other sources is enforced by the caller: ``build_config``
        applies this after a config file load and before an explicit
        ``--judge-timeout`` assignment.
        """
        import math

        raw = os.environ.get(JUDGE_TIMEOUT_ENV_VAR)
        if raw is None or not str(raw).strip():
            return
        try:
            val = float(str(raw).strip())
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{JUDGE_TIMEOUT_ENV_VAR} must be a number of seconds; got {raw!r}"
            ) from exc
        if not math.isfinite(val) or val <= 0:
            raise ValueError(
                f"{JUDGE_TIMEOUT_ENV_VAR} must be a finite positive number of seconds; "
                f"got {val!r}"
            )
        self.judge_timeout_sec = val

    def validate_costs(self) -> None:
        """Reject a spend rate that cannot mean what a rate means.

        Cold review round 1, finding 9. ``table_judge_adjudicator_cost_per_call_usd``
        is compared against the per-page cap and the remaining document budget
        BEFORE a call and then recorded as that call's cost. A negative rate
        therefore passes every pre-call check and *reduces* the document's
        total after each call, manufacturing budget for later paid calls that
        the user's cap was set to forbid. A NaN or an infinity is worse: every
        comparison against NaN is False, so the cap silently stops existing.

        Checked at construction AND after a YAML restore, because
        ``from_file`` assigns fields onto an already-constructed object and
        would otherwise never re-enter ``__post_init__``.
        """
        import math

        rate = self.table_judge_adjudicator_cost_per_call_usd
        try:
            rate = float(rate)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "table_judge_adjudicator_cost_per_call_usd must be a number, got "
                f"{self.table_judge_adjudicator_cost_per_call_usd!r}"
            ) from exc
        if not math.isfinite(rate) or rate < 0:
            raise ValueError(
                "table_judge_adjudicator_cost_per_call_usd must be a finite, "
                f"non-negative number of USD; got {rate!r}. A negative rate would "
                "create budget instead of consuming it, and a non-finite one "
                "disables the per-page cap silently."
            )
        self.table_judge_adjudicator_cost_per_call_usd = rate

        judge_timeout = self.judge_timeout_sec
        try:
            judge_timeout = float(judge_timeout)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"judge_timeout_sec must be a number of seconds; got {self.judge_timeout_sec!r}"
            ) from exc
        if not math.isfinite(judge_timeout) or judge_timeout <= 0:
            raise ValueError(
                "judge_timeout_sec must be a finite positive number of seconds; "
                f"got {judge_timeout!r}"
            )
        self.judge_timeout_sec = judge_timeout

        # GH-678 round 2: the per-page cap needs the same treatment, and now
        # NEEDS it. Before this ticket, a YAML config never set
        # ``max_cost_per_page_pinned``, so ``zero_cap_pinned_forbids_cloud``'s
        # ``bool(pinned) and (value <= 0.0)`` short-circuited on the first
        # operand and the comparison never ran -- a malformed YAML value was
        # inert. Pinning on key presence removes that short-circuit, so
        # ``max_cost_per_page:`` with no value (YAML null) or a quoted ``"0"``
        # would reach the comparison and raise TypeError three frames deep in
        # provider routing, on a function called on essentially every run.
        # Fail at config load with a message naming the key instead.
        cap = self.max_cost_per_page
        if isinstance(cap, bool):
            # YAML reads a bare ``false`` as a bool, which compares equal to 0
            # and would silently forbid ALL cloud egress. That is a policy the
            # user never wrote; refuse rather than infer it.
            raise ValueError(
                f"max_cost_per_page must be a number of USD, got the boolean {cap!r}. "
                "Write 0 to forbid paid cloud calls."
            )
        try:
            cap = float(cap)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"max_cost_per_page must be a number of USD, got {self.max_cost_per_page!r}"
            ) from exc
        if not math.isfinite(cap):
            # A NaN cap disables itself silently: every comparison against NaN
            # is False, so no page ever exceeds it.
            raise ValueError(
                f"max_cost_per_page must be a finite number of USD; got {cap!r}. "
                "A non-finite cap silently stops capping."
            )
        self.max_cost_per_page = cap

    def get_engines_by_priority(self) -> list[EngineType]:
        """Get enabled engines sorted by priority."""
        return sorted(self.enabled_engines, key=lambda e: ENGINE_PRIORITY.get(e, 99))

    @classmethod
    def from_file(cls, path: Path | str) -> "PipelineConfig":
        """Load configuration from a YAML file."""
        import yaml

        with open(path) as f:
            data = yaml.safe_load(f) or {}

        config = cls()

        # Engine routing
        if "primary_engine" in data:
            config.primary_engine = EngineType(data["primary_engine"])
        if "local_engine" in data:
            config.local_engine = EngineType(data["local_engine"])
        if "fallback_chain" in data:
            config.fallback_chain = [EngineType(e) for e in data["fallback_chain"]]
        elif "fallback_engine" in data:
            # Legacy: single engine -> wrap in a list
            config.fallback_chain = [EngineType(data["fallback_engine"])]
        if "figures_engine" in data:
            config.figures_engine = EngineType(data["figures_engine"])
        if "enabled_engines" in data:
            config.enabled_engines = [EngineType(e) for e in data["enabled_engines"]]

        # Everything else: restored generically from the dataclass definition, so
        # a field added to PipelineConfig persists through a config file without
        # anyone remembering to add its name here (#240).
        for f in dataclasses.fields(cls):
            if f.name not in _FROM_FILE_EXPLICIT_FIELDS and f.name in data:
                setattr(config, f.name, data[f.name])

        # GH-678: mirror the CLI (cli.py's ``_explicitly_given("max_cost_per_page")``
        # block). A YAML ``max_cost_per_page`` key is present -> the user stated a
        # cap, exactly like passing --max-cost-per-page -- so it pins the same way,
        # regardless of the value. Pinning on key-PRESENCE (not on value-is-zero) is
        # what keeps a nonzero YAML cap (e.g. 5) behaving identically to a nonzero
        # CLI cap; only ``zero_cap_pinned_forbids_cloud`` (providers.py) then decides
        # whether a pinned cap of <= 0.0 forbids cloud. Before this, a config-file
        # user writing ``max_cost_per_page: 0`` expecting no cloud egress still got
        # cloud calls, because only the CLI flag ever set the pin.
        if "max_cost_per_page" in data:
            config.max_cost_per_page_pinned = True

        # GH-825: the same shape, one field over. ``cli.py``'s ``--qwen-model``
        # block sets ``qwen_model`` AND ``qwen_model_pinned`` together, but
        # ``qwen_model`` is not in ``_FROM_FILE_EXPLICIT_FIELDS``, so the generic
        # ``setattr`` loop above sets the value and never touches the pin. Rule 1
        # of ``resolve_qwen_intent`` ("explicit pin -> pass the model through
        # unchanged") therefore never fired for a YAML-set model: a config file
        # naming ``qwen_model: qwen3.5:cloud`` on a local or ``auto`` backend was
        # silently resolved to the local instruct model instead, while the SAME
        # model given as ``--qwen-model`` was honoured. Pin on key PRESENCE, as
        # GH-678 does directly above: a present key is a stated choice whatever
        # its value, so a YAML model that happens to equal the default still
        # counts as stated.
        # GH-834: validate BEFORE pinning. The pin above removed the path that
        # used to launder a malformed value: on a local or ``auto`` backend an
        # unpinned ``qwen_model`` was discarded by rule 3 of
        # ``resolve_qwen_intent`` and replaced with the known-good local model,
        # so ``qwen_model: 3`` never reached an engine. Honouring the pin makes
        # that value newly reachable -- it is now passed through rule 1 verbatim
        # and surfaces as a subprocess failure far from the config file that
        # caused it. Fail at load with the key's name instead, the same shape as
        # the unknown-key and removed-key errors below. An EMPTY string is
        # deliberately NOT rejected here: ``--qwen-model ""`` pins an empty name
        # too, and diverging from the CLI would reintroduce exactly the
        # channel-dependent behaviour GH-825 removed.
        if "qwen_model" in data:
            if not isinstance(config.qwen_model, str):
                raise ValueError(
                    f"'qwen_model' must be a string in config file {path}; got "
                    f"{config.qwen_model!r}. It is passed to the engine as a model "
                    "name once a config file states it (GH-825), so a non-string "
                    "value is rejected at load rather than failing later in the "
                    "engine subprocess."
                )
            config.qwen_model_pinned = True

        if "output_dir" in data:
            config.output_dir = Path(data["output_dir"])

        # HPC config -- only allow known fields to prevent injection
        unknown_hpc: list[str] = []
        if "hpc" in data and isinstance(data["hpc"], dict):
            allowed = {f.name for f in dataclasses.fields(HPCConfig)}
            hpc_data = {k: v for k, v in data["hpc"].items() if k in allowed}
            config.hpc = HPCConfig(**hpc_data)
            unknown_hpc = sorted(f"hpc.{k}" for k in data["hpc"] if k not in allowed)
        elif "hpc" in data:
            # A non-mapping ``hpc:`` silently yielded the default HPCConfig, which is
            # the same silent-drop failure this rule exists to prevent.
            unknown_hpc = ["hpc (must be a mapping)"]

        # An unrecognised key is a typo or a stale setting. Dropping it silently is
        # exactly how a spend cap or a mode switch fails to take effect with no
        # signal at any level, so it fails the load instead (#240).
        #
        # Keys are stringified before sorting: YAML permits non-string keys, and a
        # bare ``1:`` would otherwise crash on the sort/join while building the very
        # message meant to explain the problem.
        # A field socr has DELETED is reported by name, not as a typo (see
        # ``_FROM_FILE_REMOVED_FIELDS``). Same doctrine as the unknown-key error
        # below: never let a setting a user believes is in force vanish silently.
        removed = sorted(k for k in data if k in _FROM_FILE_REMOVED_FIELDS)
        if removed:
            detail = "; ".join(f"'{k}': {_FROM_FILE_REMOVED_FIELDS[k]}" for k in removed)
            raise ValueError(
                f"Removed setting(s) in config file {path}: {', '.join(removed)}. {detail}."
            )

        known = {f.name for f in dataclasses.fields(cls)} | _FROM_FILE_LEGACY_KEYS
        unknown = sorted(str(k) for k in data if k not in known) + unknown_hpc
        if unknown:
            raise ValueError(
                f"Unrecognised key(s) in config file {path}: {', '.join(unknown)}. "
                "Valid top-level keys are the field names of PipelineConfig "
                "(plus the legacy alias 'fallback_engine'); keys under 'hpc' are the "
                "field names of HPCConfig — both defined in socr/core/config.py. "
                "A key socr does not recognise is rejected rather than ignored, so a "
                "typo cannot silently drop a setting."
            )

        # A value restored from YAML never passed through ``__post_init__``.
        config.validate_costs()
        config.apply_judge_timeout_env()
        config.validate_costs()
        return config

    @classmethod
    def load(
        cls, profile: str | None = None, config_path: Path | str | None = None
    ) -> "PipelineConfig":
        """Load configuration from profile or custom path.

        Search order:
            1. config_path if provided
            2. ~/.config/socr/{profile}.yaml
            3. ~/.config/socr/config.yaml
            4. Default PipelineConfig()
        """
        config_dir = Path.home() / ".config" / "socr"

        if config_path:
            path = Path(config_path)
            if path.exists():
                return cls.from_file(path)
            raise FileNotFoundError(f"Config file not found: {path}")

        if profile:
            profile_path = (config_dir / f"{profile}.yaml").resolve()
            if not profile_path.is_relative_to(config_dir.resolve()):
                raise ValueError(f"Invalid profile name: {profile!r}")
            if profile_path.exists():
                return cls.from_file(profile_path)
            raise FileNotFoundError(f"Profile not found: {profile_path}")

        default_path = config_dir / "config.yaml"
        if default_path.exists():
            return cls.from_file(default_path)

        config = cls()
        config.apply_judge_timeout_env()
        config.validate_costs()
        return config


# Backward-compat property: ``config.fallback_engine`` reads/writes the first
# element of ``fallback_chain``.  Defined outside the class body so that
# @dataclass doesn't treat it as a field.


def _fallback_engine_get(self: PipelineConfig) -> EngineType | None:
    return self.fallback_chain[0] if self.fallback_chain else None


def _fallback_engine_set(self: PipelineConfig, value: EngineType) -> None:
    self.fallback_chain = [value]


PipelineConfig.fallback_engine = property(_fallback_engine_get, _fallback_engine_set)  # type: ignore[attr-defined]


def retired_d0_table_crop_fields(config: PipelineConfig) -> list[str]:
    """Return any retired Stage-1 inline table-crop (D0) fields set on *config*.

    GH-1468 / W5-01 retired the Stage-1 dual-pass / OCRia inline table-crop
    lane. See ``socr-refinalize-tables`` for an offline Stage-2 alternative.
    """
    active: list[str] = []
    if config.dual_pass_tables:
        active.append("dual_pass_tables")
    if config.auto_patch_tables:
        active.append("auto_patch_tables")
    if config.ocria_table_crops:
        active.append("ocria_table_crops")
    for field_name in (
        "ocria_model",
        "ocria_base_url",
        "ocria_second_reader_model",
        "ocria_second_reader_base_url",
    ):
        val = getattr(config, field_name, "")
        if val:
            active.append(field_name)
    return active
