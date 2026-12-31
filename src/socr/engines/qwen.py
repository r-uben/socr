"""Qwen-VL OCR engine adapter.

CLI: qwen-ocr process <path> -o <dir> [--backend auto|ollama|vllm|api]
     [--prefer cost|quality|speed] [--dpi N] [-w N] [-q] [--verbose] [--reprocess]
Click group — requires explicit 'process' subcommand. See ../ocr/qwen-ocr-cli.

Qwen-VL is the strongest *open* OCR family on social-science / historical documents
(socOCRbench ~0.47-0.58 vs GLM 0.37, DeepSeek 0.09), so it leads socr's local tier.

Availability here reflects the **local ollama backend** (qwen3-vl), matching how the
glm/deepseek adapters gate on their Ollama models — that is the free, local role socr
uses this engine for. The standalone CLI's vllm/api backends are reachable by setting
``config.qwen_backend`` explicitly; the CLI's ``--backend auto`` then picks what is live.

Backend/model resolution is centralised in ``resolve_qwen_intent`` below so there is
exactly ONE place that maps (backend, model-pin) → (resolved-backend, resolved-model).
"""

import logging
import os
from pathlib import Path

from socr.core.config import PipelineConfig
from socr.core.ollama_utils import DEFAULT_PROBE_TIMEOUT_SEC
from socr.core.ollama_utils import check_ollama_model as _check_ollama_model
from socr.core.ollama_utils import probe_model_generation
from socr.engines.base import BaseEngine

logger = logging.getLogger(__name__)

# Local tier model. Validated 2026-06-13 on the owner's hard pages
# ([[reference-local-ocr-benchmark-jun2026]]): the A3B MoE (~3B active/token) reconstructs
# dense multi-column tables with exact digits AND recovers signs native extraction corrupts,
# at ~1-2 min/page on Metal. MUST be the INSTRUCT (non-thinking) build: the default
# `qwen3-vl:30b` thinking build runs away on dense 11-column tables (5000+ thinking tokens,
# never emits) and neither `think:false` nor `/no_think` suppress it on Ollama 0.30.8. The
# dense `qwen3-vl:8b` collapses dense tables and is slow — do not use it as the local tier.
OLLAMA_MODEL = "qwen3-vl:30b-a3b-instruct"

# Backends that resolve to the local Ollama layer.  All other values ("vllm", "api")
# route to non-local infrastructure and must not have their model strings rewritten.
_LOCAL_BACKENDS: frozenset[str] = frozenset({"auto", "ollama"})
#: Public name of the same set, for callers outside this package (#1080).
LOCAL_BACKENDS = _LOCAL_BACKENDS
#: The one qwen-ocr backend that is always a cloud provider (DashScope or OpenRouter).
CLOUD_BACKEND = "api"


def _probe_cloud(model: str) -> tuple[bool, str]:
    """A real 1-token generation on *model* at the resolved Ollama host."""
    from socr.core.ollama_utils import resolve_ollama_host

    return probe_model_generation(
        resolve_ollama_host().rstrip("/"), model, DEFAULT_PROBE_TIMEOUT_SEC
    )


def cloud_model_available() -> bool:
    """Whether the Ollama-Cloud rung is reachable right now.

    GH-46-E2. Deliberately a module-level function rather than a
    ``QwenEngine`` method, and deliberately separate from
    ``QwenEngine.is_available()``:

    - ``is_available()`` probes the LOCAL tier — ``VLLM_BASE_URL`` or the local
      instruct build (``OLLAMA_MODEL``). It returns False on a machine that can
      only reach cloud, so it cannot stand in for cloud reachability.
    - ``PROFILE_QWEN_LOCAL`` and ``PROFILE_QWEN_CLOUD`` share one
      ``EngineType.QWEN``, so the ladder needs one signal *per backend* to emit
      them as distinct rungs. One engine object cannot answer for both.
    - Keeping it off the engine class also keeps the two probes independently
      patchable. A test that stubs ``get_engine`` gets a mock whose every
      attribute is truthy, which would make a method-based cloud probe pass
      vacuously and hide the real gate.

    GH-905: "reachable" means a real 1-token generation on the exact cloud
    model succeeds (``think: false``, bounded by ``run_killable``), NOT that
    ``ollama list`` shows it. Ollama Cloud retired ``qwen3.5:cloud`` on
    2026-09-25 (410 Gone on every call) yet the daemon still lists it, so the
    previous listing-based check emitted the dead rung and every escalated
    page hit it. A 410 (or any HTTP error, refused connection, or timeout)
    now reads as unavailable. ``PROFILE_QWEN_CLOUD`` is no longer part of the
    DEFAULT ladder (``_available_engines_for_agentic``); this probe gates
    only a caller that names that profile explicitly.

    The model name comes from ``PROFILE_QWEN_CLOUD`` so the profile registry
    stays the single source of truth for what the cloud rung actually runs.

    Note the shared precondition this does NOT re-check: the ``qwen-ocr`` CLI.
    Both rungs are driven by it, and its absence is already surfaced by the
    local probe and by the provider's own failure path.
    """
    from socr.core.providers import PROFILE_QWEN_CLOUD

    available, _reason = _probe_cloud(PROFILE_QWEN_CLOUD.model)
    return available


def pinned_cloud_qwen_model(config: PipelineConfig) -> str:
    """The cloud model the qwen rung would run on a local/auto backend, else "".

    GH-905. ``--qwen-model x:cloud`` pins the tag verbatim (``resolve_qwen_intent``
    rule 1); the local build (``OLLAMA_MODEL``) is then NOT what will run, so it
    is not what availability may be decided on.
    """
    from socr.core.providers import is_cloud_model

    backend, model = resolve_qwen_intent(config)
    return model if backend in _LOCAL_BACKENDS and is_cloud_model(model) else ""


def pinned_cloud_model_available(config: PipelineConfig) -> tuple[bool, str]:
    """``(available, reason)`` for the pinned cloud qwen model, by a real generation.

    GH-905 (cubic P1). On a host with no local qwen pull, ``QwenEngine.is_available``
    (local build) says no and the documented cloud opt-in would be dropped before
    any policy or probe ran. This probes THE PINNED MODEL instead, with the same
    1-token ``think:false`` generation as ``cloud_model_available``; a 410 or any
    error reads as unavailable and the reason is returned so the caller can
    surface it. Returns ``(False, "")`` when nothing cloud is pinned.
    """
    model = pinned_cloud_qwen_model(config)
    if not model:
        return False, ""
    ok, reason = _probe_cloud(model)
    return ok, "" if ok else f"{model}: {reason}"


def resolve_qwen_intent(config: PipelineConfig) -> tuple[str, str]:
    """Return (resolved_backend, resolved_model) for the qwen-ocr-cli invocation.

    Rules (in priority order):
    1. Explicit user pin (``config.qwen_model_pinned``): pass model through unchanged.
    2. Non-local backend ("vllm", "api") without a pin: request ``config.qwen_vllm_model``
       (the exact model the OpenAI-compatible server is serving), falling back to
       ``config.qwen_model`` only if ``qwen_vllm_model`` is blank. The CLI's own default
       must never be relied on here: a mismatched model name makes the server 404.
    3. Local/auto backend ("auto", "ollama") without a pin: use ``OLLAMA_MODEL``,
       the validated instruct MoE.  A cloud model string must never reach a local backend
       via this path.

    Returns a ``(backend, model)`` tuple.  GH-384: the BACKEND may now be rewritten too --
    ``auto`` with ``VLLM_BASE_URL`` set resolves to ``"vllm"`` before the rules above are
    applied, so rule 2 (not rule 3) governs the model for that case. Every caller reads
    this one answer: ``_build_command`` builds ``--backend``/``--model`` from it,
    ``process_document`` gates availability on it, and ``resolved_provenance`` records it.
    An explicit backend is never rewritten, in either direction.

    When the run forbids cloud calls, any other ``auto`` resolves to ``"ollama"``.
    qwen-ocr's own ``auto`` tries vLLM, Ollama, then the cloud API, so a stopped Ollama
    would otherwise send the page to a cloud provider.
    """
    from socr.core.providers import cloud_forbidden_by, qwen_auto_resolves_to_openai

    backend = config.qwen_backend
    model = config.qwen_model

    # GH-384: ``auto`` is not a transport. When VLLM_BASE_URL is set, ``auto``
    # IS the vLLM path -- the same rule ``QwenEngine.is_available`` and
    # ``_local_backend_is_openai_compatible`` already use. Resolving it HERE,
    # rather than only at the recording site, is what keeps the invocation and
    # the manifest telling one story: ``_build_command`` reads this function,
    # so the ``--backend``/``--model`` the CLI receives and the provenance the
    # sidecar records now come from a single answer. GH-370 fixed the record
    # while leaving the command saying ``--backend auto``; that was the same
    # drift inverted.
    if backend == "auto" and qwen_auto_resolves_to_openai(config):
        backend = "vllm"
    elif backend == "auto" and cloud_forbidden_by(config):
        backend = "ollama"

    if config.qwen_model_pinned:
        # Explicit user override — honour it verbatim, regardless of backend.
        resolved_model = model
    elif backend in _LOCAL_BACKENDS:
        # Local/auto path: always use the validated instruct MoE unless the user pinned
        # something else.  This prevents a cloud model string (e.g. qwen3.5:cloud) from
        # silently landing on the local Ollama runtime.
        resolved_model = OLLAMA_MODEL
    else:
        # vllm / api: the qwen-ocr CLI must request the EXACT model the vLLM server
        # is serving. Use config.qwen_vllm_model (e.g. Qwen/Qwen3-VL-30B-A3B-Instruct);
        # without it the CLI sends its own default model name and the server 404s.
        resolved_model = config.qwen_vllm_model or model

    logger.info(
        "[qwen] resolved backend=%r model=%r (pinned=%s)",
        backend,
        resolved_model,
        config.qwen_model_pinned,
    )
    return backend, resolved_model


class QwenEngine(BaseEngine):
    """Adapter for qwen-ocr-cli."""

    @property
    def name(self) -> str:
        return "qwen"

    @property
    def cli_command(self) -> str:
        return "qwen-ocr"

    def resolved_model_version(self, config: PipelineConfig) -> str:
        """The model actually sent to qwen-ocr, not the raw config field (#231).

        The base implementation reads ``config.qwen_model``, which for this
        engine is a sentinel meaning "not user-pinned" and defaults to the
        empty string. So on a default run the fingerprint recorded no model at
        all, and on a vllm/sglang/api run it recorded the sentinel rather than
        ``qwen_vllm_model`` -- the model the OpenAI-compatible server is
        actually serving. Two runs on different backends could therefore share
        a fingerprint and resume across each other's pages.

        ``resolve_qwen_intent`` is the same call that builds the CLI's
        ``--model`` argument, so reading it here keeps the fingerprint and the
        invocation from drifting apart.
        """
        _backend, model = resolve_qwen_intent(config)
        return model

    def is_available(self) -> bool:
        """CLI installed AND a usable backend.

        Local path: the instruct MoE (OLLAMA_MODEL) must be pulled in Ollama.
        vLLM path (e.g. HPC, where Ollama is forbidden on server GPUs): when
        ``VLLM_BASE_URL`` is set the qwen-ocr CLI serves via vLLM, so the local
        Ollama model is NOT required. Mirrors qwen-ocr's own backend gate.
        """
        if not super().is_available():
            return False
        if os.environ.get("VLLM_BASE_URL"):
            return True
        error = _check_ollama_model(OLLAMA_MODEL)
        if error:
            logger.debug(f"[{self.name}] {error}")
            return False
        return True

    def process_document(self, pdf_path, output_dir, config):
        """Process document, pre-checking the Ollama model for the local backend.

        GH-391: the gate asks the RESOLVED backend, not the raw config value.
        ``auto`` is not a transport: with ``VLLM_BASE_URL`` set it means vLLM,
        which is exactly the HPC deployment where Ollama is absent by policy.
        Reading the raw value here refused such a run as ``MODEL_UNAVAILABLE``
        while ``is_available`` above already allowed it and
        ``resolve_qwen_intent`` already rewrote it -- the third copy of the same
        rule, disagreeing with the other two. An explicit ``ollama`` still
        requires the local model.

        The cloud policy is checked here as well as in the routing ladder, because
        ``socr benchmark`` calls this method directly.
        """
        from socr.core.providers import cloud_pinned_qwen_refusal

        error = cloud_pinned_qwen_refusal(config)
        if not error and resolve_qwen_intent(config)[0] in _LOCAL_BACKENDS:
            error = _check_ollama_model(OLLAMA_MODEL)
        if error:
            from socr.core.result import DocumentStatus, EngineResult, FailureMode

            logger.error(f"[{self.name}] {error}")
            return EngineResult(
                document_path=pdf_path,
                engine=self.name,
                status=DocumentStatus.ERROR,
                failure_mode=FailureMode.MODEL_UNAVAILABLE,
                error=error,
                processing_time=0.0,
            )
        return super().process_document(pdf_path, output_dir, config)

    def _build_command(
        self,
        pdf_path: Path,
        output_dir: Path,
        config: PipelineConfig,
    ) -> list[str]:
        backend, model = resolve_qwen_intent(config)
        cmd = [
            self.cli_command,
            "process",
            str(pdf_path),
            "-o",
            str(output_dir),
            "--backend",
            backend,
            "--dpi",
            str(config.render_dpi),
        ]
        if model:
            cmd.extend(["--model", model])
        if config.workers > 1:
            cmd.extend(["-w", str(config.workers)])
        if config.quiet:
            cmd.append("-q")
        if config.verbose:
            cmd.append("--verbose")
        if config.reprocess:
            cmd.append("--reprocess")
        return cmd

    def _process_multipanel_page(
        self,
        pdf_path: Path,
        page_num: int,
        clips: list[tuple[str, object]],
        rotation: int,
        config: PipelineConfig,
        *,
        dpi: int,
        subprocess_timeout: float | None,
    ):
        """Render each table panel crop upright and OCR them via qwen-ocr."""
        import subprocess
        import tempfile
        import time

        import fitz
        from PIL import Image

        from socr.core.pdf import open_pdf
        from socr.core.result import FailureMode, PageOutput, PageStatus
        from socr.routing.cascade_policy import extract_cli_actionable_error, parse_token_usage

        start_time = time.time()
        effective_timeout = subprocess_timeout if subprocess_timeout is not None else config.timeout
        with tempfile.TemporaryDirectory() as tmpdir:
            images_dir = Path(tmpdir) / "images"
            images_dir.mkdir()
            cli_out = Path(tmpdir) / "out"
            crop_map: dict[int, str] = {}
            with open_pdf(pdf_path) as doc:
                page = doc[page_num - 1]
                mat = fitz.Matrix(dpi / 72, dpi / 72)
                if rotation:
                    mat = mat.prerotate(rotation)
                for idx, (label, clip_rect) in enumerate(clips, start=1):
                    stem = f"page_{page_num:04d}_{idx:02d}_{label}"
                    crop_map[idx] = stem
                    pix = page.get_pixmap(matrix=mat, clip=clip_rect)
                    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    img.save(images_dir / f"{stem}.png")

            cmd = self._build_command(images_dir, cli_out, config)
            logger.info(
                "[%s] Processing multi-panel p%d (%d crops): %s",
                self.name,
                page_num,
                len(clips),
                " ".join(cmd),
            )
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                )
            except subprocess.TimeoutExpired:
                return PageOutput(
                    page_num=page_num,
                    status=PageStatus.ERROR,
                    engine=self.name,
                    failure_mode=FailureMode.TIMEOUT,
                    audit_passed=False,
                    error=f"Timeout after {effective_timeout}s",
                    processing_time=time.time() - start_time,
                )

            inp_tok, out_tok = parse_token_usage(result.stderr or "", result.stdout or "")
            import re

            _failed_placeholder_re = re.compile(r"\*\[OCR failed for page \d+\]\*", re.IGNORECASE)

            def _read_crop_parts(
                out_root: Path, src_root: Path, cmap: dict[int, str]
            ) -> tuple[dict[int, str], str | None]:
                agg, err = self._read_aggregated_pages(out_root, src_root, cmap)
                found: dict[int, str] = {}
                for cidx in sorted(cmap):
                    stem = cmap[cidx]
                    txt = self._read_page_output(stem, out_root, scan_root=src_root)
                    if not txt and agg is not None:
                        txt = agg.get(cidx)
                    if txt and txt.strip():
                        cleaned_part = re.sub(r"^\s*##\s+Page\s+\d+\s*\n+", "", txt).strip()
                        if cleaned_part and not _failed_placeholder_re.search(cleaned_part):
                            found[cidx] = cleaned_part
                return found, err

            parts_by_idx, agg_err = _read_crop_parts(cli_out, images_dir, crop_map)
            missing_indices = [idx for idx in sorted(crop_map) if idx not in parts_by_idx]
            combined_log = f"{result.stderr or ''}\n{result.stdout or ''}".lower()
            recovered_by_retry = False

            if missing_indices and (
                "token repeat limit reached" in combined_log or bool(parts_by_idx)
            ):
                from socr.routing.panel_crops import bisect_crop_upright

                retry_images = Path(tmpdir) / "retry_images"
                retry_out = Path(tmpdir) / "retry_out"
                retry_images.mkdir()
                retry_map: dict[int, str] = {}
                retry_pairs: list[tuple[int, int, int]] = []
                next_ridx = 1
                with open_pdf(pdf_path) as doc:
                    page = doc[page_num - 1]
                    for orig_idx in missing_indices:
                        label, clip_rect = clips[orig_idx - 1]
                        halves = bisect_crop_upright(page, clip_rect, rotation)
                        if halves is None:
                            continue
                        a_idx, b_idx = next_ridx, next_ridx + 1
                        next_ridx += 2
                        for sub_idx, suffix, sub_rect in (
                            (a_idx, "a", halves[0]),
                            (b_idx, "b", halves[1]),
                        ):
                            stem = f"page_{page_num:04d}_{orig_idx:02d}_{label}_{suffix}"
                            retry_map[sub_idx] = stem
                            pix = page.get_pixmap(matrix=mat, clip=sub_rect)
                            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                            img.save(retry_images / f"{stem}.png")
                        retry_pairs.append((orig_idx, a_idx, b_idx))

                if retry_pairs:
                    remaining = (
                        max(10.0, effective_timeout - (time.time() - start_time))
                        if effective_timeout is not None
                        else None
                    )
                    retry_cmd = self._build_command(retry_images, retry_out, config)
                    logger.info(
                        "[%s] Retrying %d failed multi-panel crop(s) bisected on p%d",
                        self.name,
                        len(retry_pairs),
                        page_num,
                    )
                    try:
                        retry_res = subprocess.run(
                            retry_cmd,
                            capture_output=True,
                            text=True,
                            timeout=remaining,
                        )
                        r_in, r_out = parse_token_usage(
                            retry_res.stderr or "", retry_res.stdout or ""
                        )
                        if r_in is not None:
                            inp_tok = (inp_tok or 0) + r_in
                        if r_out is not None:
                            out_tok = (out_tok or 0) + r_out
                        retry_parts, _ = _read_crop_parts(retry_out, retry_images, retry_map)
                        for orig_idx, a_idx, b_idx in retry_pairs:
                            if a_idx in retry_parts and b_idx in retry_parts:
                                parts_by_idx[orig_idx] = (
                                    f"{retry_parts[a_idx]}\n\n{retry_parts[b_idx]}"
                                )
                        if retry_res.returncode == 0 and len(parts_by_idx) == len(clips):
                            recovered_by_retry = True
                    except subprocess.TimeoutExpired:
                        return PageOutput(
                            page_num=page_num,
                            status=PageStatus.ERROR,
                            engine=self.name,
                            failure_mode=FailureMode.TIMEOUT,
                            audit_passed=False,
                            error=f"Timeout after {effective_timeout}s",
                            processing_time=time.time() - start_time,
                        )

            if not parts_by_idx:
                if result.returncode != 0:
                    detail = extract_cli_actionable_error(
                        result.stderr or "",
                        result.stdout or "",
                        returncode=result.returncode,
                    )
                    return PageOutput(
                        page_num=page_num,
                        status=PageStatus.ERROR,
                        engine=self.name,
                        failure_mode=FailureMode.CLI_ERROR,
                        audit_passed=False,
                        error=f"CLI exited {result.returncode}: {detail}",
                        llm_input_tokens=inp_tok,
                        llm_output_tokens=out_tok,
                        processing_time=time.time() - start_time,
                    )
                return PageOutput(
                    page_num=page_num,
                    status=PageStatus.ERROR,
                    engine=self.name,
                    failure_mode=FailureMode.EMPTY_OUTPUT,
                    audit_passed=False,
                    error=agg_err or f"Multi-panel qwen OCR returned no crops for p{page_num}",
                    llm_input_tokens=inp_tok,
                    llm_output_tokens=out_tok,
                    processing_time=time.time() - start_time,
                )
            if len(parts_by_idx) < len(clips):
                return PageOutput(
                    page_num=page_num,
                    status=PageStatus.ERROR,
                    engine=self.name,
                    failure_mode=FailureMode.CLI_ERROR,
                    audit_passed=False,
                    error=(
                        f"Multi-panel qwen OCR incomplete on p{page_num} "
                        f"({len(parts_by_idx)}/{len(clips)} crops)"
                    ),
                    llm_input_tokens=inp_tok,
                    llm_output_tokens=out_tok,
                    processing_time=time.time() - start_time,
                )
            if result.returncode != 0 and not recovered_by_retry:
                detail = extract_cli_actionable_error(
                    result.stderr or "",
                    result.stdout or "",
                    returncode=result.returncode,
                )
                return PageOutput(
                    page_num=page_num,
                    status=PageStatus.ERROR,
                    engine=self.name,
                    failure_mode=FailureMode.CLI_ERROR,
                    audit_passed=False,
                    error=f"CLI exited {result.returncode}: {detail}",
                    llm_input_tokens=inp_tok,
                    llm_output_tokens=out_tok,
                    processing_time=time.time() - start_time,
                )
            merged = "\n\n".join(parts_by_idx[idx] for idx in sorted(crop_map))
            return PageOutput(
                page_num=page_num,
                text=self._clean_output(merged, engine=self.name),
                status=PageStatus.SUCCESS,
                engine=self.name,
                audit_passed=True,
                llm_input_tokens=inp_tok,
                llm_output_tokens=out_tok,
                processing_time=time.time() - start_time,
            )

    def process_pages(
        self,
        pdf_path: Path,
        page_nums: list[int],
        config: PipelineConfig,
        dpi: int = 200,
        subprocess_timeout: float | None = None,
    ):
        """OCR pages via qwen-ocr, splitting multi-panel tables into per-panel crops."""
        from socr.core.born_digital import upright_rotation_for
        from socr.core.pdf import open_pdf
        from socr.core.providers import cloud_pinned_qwen_refusal
        from socr.routing.panel_crops import plan_multipanel_crops

        error = cloud_pinned_qwen_refusal(config)
        if error:
            from socr.core.result import FailureMode, PageOutput, PageStatus

            logger.error(f"[{self.name}] {error}")
            return [
                PageOutput(
                    page_num=pn,
                    status=PageStatus.ERROR,
                    engine=self.name,
                    failure_mode=FailureMode.MODEL_UNAVAILABLE,
                    audit_passed=False,
                    error=error,
                    processing_time=0.0,
                )
                for pn in page_nums
            ]

        panel_plans: dict[int, tuple[list[tuple[str, object]], int]] = {}
        try:
            with open_pdf(pdf_path) as doc:
                for pn in page_nums:
                    if 1 <= pn <= len(doc):
                        page = doc[pn - 1]
                        clips = plan_multipanel_crops(page)
                        if clips and len(clips) >= 2:
                            panel_plans[pn] = (clips, upright_rotation_for(page))
        except Exception:
            panel_plans = {}

        if not panel_plans:
            return super().process_pages(
                pdf_path, page_nums, config, dpi=dpi, subprocess_timeout=subprocess_timeout
            )

        normal_pages = [pn for pn in page_nums if pn not in panel_plans]
        results_by_page: dict[int, object] = {}
        if normal_pages:
            for out in super().process_pages(
                pdf_path, normal_pages, config, dpi=dpi, subprocess_timeout=subprocess_timeout
            ):
                results_by_page[out.page_num] = out

        for pn in page_nums:
            if pn in panel_plans:
                clips, rot = panel_plans[pn]
                results_by_page[pn] = self._process_multipanel_page(
                    pdf_path,
                    pn,
                    clips,
                    rot,
                    config,
                    dpi=max(dpi, 250),
                    subprocess_timeout=subprocess_timeout,
                )

        return [results_by_page[pn] for pn in page_nums]
