"""The papers library: processing driven by the library's own config (GH-964).

The library config (``~/papers/config.yaml``) is the single description of where
things live. Nothing here hardcodes a subfolder name: every path comes from the
config, is expanded and resolved against ``root``, and is validated on load.

Safety rules, each enforced in code rather than by convention:

* an existing text directory is never written into (``process_new``);
* promotion moves the old directory to the archive under a dated name and never
  deletes (``promote``);
* ``backup.rclone_remote`` is parsed and surfaced, never read from or written to.
"""

from __future__ import annotations

from socr.core.page_files import page_sidecar_paths

import ctypes
import errno
import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from ocr_output_contract import FIGURES_DIRNAME, METADATA_FILENAME

DEFAULT_CONFIG_PATH = Path("~/papers/config.yaml")

#: Optional top-level config key naming the staging directory for ``--rerun``.
STAGING_KEY = "staging"
#: Used only when the config has no ``staging`` key: a directory of this name
#: directly under ``root`` (a sibling of the other library dirs, never nested in
#: them). Documented in the README; a config key overrides it.
DEFAULT_STAGING_NAME = ".socr-staging"
#: Control files kept in ``index.dir``. Index filenames may not collide with them.
LOCK_NAME = ".library.lock"
JOURNAL_NAME = ".promote.journal.json"

#: Page statuses that make a document unverified. Non-string or absent status
#: inside a valid sidecar dict is ignored, while unreadable sidecars and
#: ``audit_passed=False`` also mark the document unverified.
_BAD_PAGE_STATUSES = frozenset({"warning", "error"})
#: The document status that is trusted (ocr_output_contract.Status.COMPLETED).
_CLEAN_DOC_STATUS = "completed"
#: The page status that counts as affirmative completion evidence.
_CLEAN_PAGE_STATUS = "success"
#: The page failure_mode value that means no recorded failure mode.
_CLEAN_FAILURE_MODE = "none"
_TABLES_TRUST_FILENAME = "tables_trust.json"
#: Hand-placed marker in a text dir (named in the library config's comments).
#: Read as evidence only; socr never writes or deletes it.
UNVERIFIED_MARKER = "UNVERIFIED.txt"

#: Three states. A legacy run has no ``status`` in its metadata: that is
#: UNKNOWN, never UNVERIFIED (the real library has 342 such documents).
VERIFIED, UNVERIFIED, UNKNOWN = "verified", "unverified", "unknown"
#: Filename pattern the pipeline writes; the config must agree with it.
_MARKDOWN_PATTERN = "{stem}.md"


class LibraryConfigError(ValueError):
    """The library config is missing a key, malformed, or unsafe. Never defaulted."""


class LibraryError(RuntimeError):
    """A refused library operation (nothing staged, already staged, ...)."""


@dataclass(frozen=True)
class LibraryConfig:
    root: Path
    pdf_dir: Path
    text_dir: Path
    markdown: str
    figures: str
    metadata: str
    index_dir: Path
    manifest: Path
    missing_text: Path
    documents: Path
    unverified: Path
    archive_dir: Path
    staging_dir: Path
    rclone_remote: str

    def text_doc_dir(self, stem: str) -> Path:
        return self.text_dir / stem

    def markdown_path(self, doc_dir: Path, stem: str) -> Path:
        return doc_dir / self.markdown.format(stem=stem)


def _require(data: Any, dotted: str) -> Any:
    node = data
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node or node[part] in (None, ""):
            raise LibraryConfigError(f"library config: missing required key '{dotted}'")
        node = node[part]
    return node


def _require_str(data: Any, dotted: str) -> str:
    value = _require(data, dotted)
    if not isinstance(value, str):
        raise LibraryConfigError(f"library config: '{dotted}' must be a string, got {value!r}")
    return value


def _resolve(root: Path, raw: str, dotted: str) -> Path:
    """Expand ``~``, resolve relative to ``root``, refuse anything that escapes it."""
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = root / p
    p = Path(os.path.normpath(p))
    if not p.is_relative_to(root):
        raise LibraryConfigError(
            f"library config: '{dotted}' = {raw!r} resolves to {p}, outside root {root}"
        )
    # normpath is lexical; a symlink inside root could still lead out.
    if not p.resolve().is_relative_to(root.resolve()):
        raise LibraryConfigError(
            f"library config: '{dotted}' = {raw!r} resolves through a symlink outside root {root}"
        )
    return p


def _leaf(raw: str, dotted: str) -> str:
    """A bare file/dir name that must stay inside its parent."""
    if "/" in raw or "\\" in raw or raw in (".", "..") or Path(raw).is_absolute():
        raise LibraryConfigError(
            f"library config: '{dotted}' = {raw!r} must be a bare name inside its directory"
        )
    return raw


def load_library_config(path: Path | str = DEFAULT_CONFIG_PATH) -> LibraryConfig:
    cfg_path = Path(path).expanduser()
    try:
        text = cfg_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise LibraryConfigError(f"library config not found: {cfg_path}") from None
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise LibraryConfigError(f"library config {cfg_path}: invalid YAML: {e}") from None
    if not isinstance(data, dict):
        raise LibraryConfigError(f"library config {cfg_path}: top level must be a mapping")

    root = Path(os.path.normpath(Path(_require_str(data, "root")).expanduser()))
    if not root.is_absolute():
        raise LibraryConfigError(f"library config: 'root' must be absolute, got {str(root)!r}")

    pdf_dir = _resolve(root, _require_str(data, "input.pdf"), "input.pdf")
    text_dir = _resolve(root, _require_str(data, "output.text"), "output.text")
    markdown = _leaf(_require_str(data, "output.document.markdown"), "output.document.markdown")
    figures = _leaf(_require_str(data, "output.document.figures"), "output.document.figures")
    metadata = _leaf(_require_str(data, "output.document.metadata"), "output.document.metadata")
    # The pipeline writes fixed document names. A config that disagrees would be
    # silently ignored by the writer, so refuse it instead.
    for key, got, want in (
        ("output.document.markdown", markdown, _MARKDOWN_PATTERN),
        ("output.document.figures", figures, FIGURES_DIRNAME),
        ("output.document.metadata", metadata, METADATA_FILENAME),
    ):
        if got != want:
            raise LibraryConfigError(
                f"library config: '{key}' = {got!r}, but the OCR pipeline writes {want!r}; "
                "the layouts cannot be reconciled"
            )

    index_dir = _resolve(root, _require_str(data, "index.dir"), "index.dir")

    def index_file(name: str) -> Path:
        return index_dir / _leaf(_require_str(data, f"index.{name}"), f"index.{name}")

    manifest = index_file("manifest")
    missing_text = index_file("missing_text")
    documents = index_file("documents")
    unverified = index_file("unverified")
    archive_dir = _resolve(root, _require_str(data, "archive.dir"), "archive.dir")
    if STAGING_KEY in data:
        staging_dir = _resolve(root, _require_str(data, STAGING_KEY), STAGING_KEY)
    else:
        staging_dir = _resolve(root, DEFAULT_STAGING_NAME, STAGING_KEY)
    remote = _require_str(data, "backup.rclone_remote")

    dirs = {
        "input.pdf": pdf_dir,
        "output.text": text_dir,
        "index.dir": index_dir,
        "archive.dir": archive_dir,
        "staging": staging_dir,
    }
    # Compare after resolve(): a symlink alias inside root is an overlap too.
    real = {k: v.resolve() for k, v in dirs.items()}
    names = list(dirs)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if real[a].is_relative_to(real[b]) or real[b].is_relative_to(real[a]):
                raise LibraryConfigError(
                    f"library config: '{a}' ({dirs[a]}) and '{b}' ({dirs[b]}) are the same "
                    "directory or nest inside each other"
                )
    files = {
        "index.manifest": manifest,
        "index.missing_text": missing_text,
        "index.documents": documents,
        "index.unverified": unverified,
        "(lock file)": index_dir / LOCK_NAME,
        "(promotion journal)": index_dir / JOURNAL_NAME,
    }
    seen: dict[str, str] = {}
    for key, f in files.items():
        folded = f.name.casefold()
        if folded in seen:
            raise LibraryConfigError(
                f"library config: '{key}' and '{seen[folded]}' resolve to the same file name "
                f"{f.name!r} (compared case-insensitively)"
            )
        seen[folded] = key

    return LibraryConfig(
        root=root,
        pdf_dir=pdf_dir,
        text_dir=text_dir,
        markdown=markdown,
        figures=figures,
        metadata=metadata,
        index_dir=index_dir,
        manifest=manifest,
        missing_text=missing_text,
        documents=documents,
        unverified=unverified,
        archive_dir=archive_dir,
        staging_dir=staging_dir,
        rclone_remote=remote,
    )


# --- scanning -----------------------------------------------------------


def list_pdfs(cfg: LibraryConfig) -> list[Path]:
    """Top-level PDFs under ``input.pdf``, sorted. The text layout is flat by stem."""
    if not cfg.pdf_dir.is_dir():
        return []
    return sorted(
        (p for p in cfg.pdf_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
        key=lambda p: p.name,
    )


def has_text(cfg: LibraryConfig, stem: str) -> bool:
    """Does the library hold TEXT for *stem*, as opposed to a record of a failure?

    A fourth site asking the same question as ``has_installable_text``, found by auditing
    every ``markdown_path(...).is_file()`` in this module rather than by review. It decides
    whether ``pending_pdfs`` still offers the PDF, so a ``[document failed: …]`` stub sitting
    in ``text/<stem>/`` would read as "done" and the document would never be looked at again.
    Nothing installs a stub through ``install_staged`` or ``promote`` any more, but an
    already-installed one (a run from before that gate, or a hand-placed directory) must
    recover rather than stay invisible: with the gate, such a stem has a text dir and no
    installable text, which ``pending_pdfs`` surfaces as BLOCKED for a human to look at,
    which is the right end state for a directory nobody can explain.
    """
    return has_installable_text(cfg, cfg.text_doc_dir(stem), stem)


def pending_pdfs(cfg: LibraryConfig) -> tuple[list[Path], list[Path]]:
    """Return (to_process, blocked).

    ``blocked`` are PDFs whose text directory exists but has no markdown (an
    interrupted or hand-edited directory). They are NOT processed: writing there
    would overwrite an existing text directory. ``--rerun`` handles them.
    """
    todo: list[Path] = []
    blocked: list[Path] = []
    for pdf in list_pdfs(cfg):
        if has_text(cfg, pdf.stem):
            continue
        (blocked if cfg.text_doc_dir(pdf.stem).exists() else todo).append(pdf)
    return todo, blocked


# --- status -------------------------------------------------------------


def _stem(stem: str) -> str:
    """A document stem from the CLI: a bare name, never a path (checked before any join)."""
    if (
        not isinstance(stem, str)
        or not stem
        or "/" in stem
        or "\\" in stem
        or "\0" in stem
        or stem in (".", "..")
        or Path(stem).is_absolute()
    ):
        raise LibraryError(f"invalid document stem {stem!r}: must be a bare name, not a path")
    return stem


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _has_tables_trust_issue(doc_dir: Path) -> bool:
    """True when ``tables_trust.json`` exists and reports distrust or is unreadable."""
    trust_path = doc_dir / _TABLES_TRUST_FILENAME
    if not (trust_path.exists() or trust_path.is_symlink()):
        return False
    trust = _read_json(trust_path)
    if not isinstance(trust, dict):
        return True
    recognized = False
    for key in ("untrusted_page_count", "table_flags_n"):
        if key in trust and trust[key] is not None:
            recognized = True
            val = trust[key]
            if type(val) is not int or val != 0:
                return True
    if "untrusted_pages" in trust and trust["untrusted_pages"] is not None:
        recognized = True
        pages_list = trust["untrusted_pages"]
        if not isinstance(pages_list, list) or bool(pages_list):
            return True
    if "pages" in trust and trust["pages"] is not None:
        recognized = True
        pages_map = trust["pages"]
        if not isinstance(pages_map, dict) or bool(pages_map):
            return True
    return not recognized


def _canonical_sidecar_page_num(sidecar: Path) -> int | None:
    """1-based page number when *sidecar* has canonical ``NNNNN.json`` naming."""
    if not (sidecar.stem.isascii() and sidecar.stem.isdigit()):
        return None
    num = int(sidecar.stem)
    if num < 1 or sidecar.name != f"{num:05d}.json":
        return None
    return num


def _has_recorded_page_mismatch(rec: dict[str, Any], file_num: int | None) -> bool:
    """True when any recorded page identity in *rec* disagrees with *file_num*."""
    for container in (rec, rec.get("winning_output")):
        if not isinstance(container, dict):
            continue
        if "page_num" in container and container["page_num"] is not None:
            recorded = container["page_num"]
            if file_num is None or type(recorded) is not int or recorded != file_num:
                return True
    return False


def doc_status(cfg: LibraryConfig, doc_dir: Path) -> dict[str, Any]:
    """Status of one processed document directory, read from what the pipeline wrote."""
    meta = _read_json(doc_dir / cfg.metadata)
    status = meta.get("status") if isinstance(meta, dict) else None
    has_status = isinstance(status, str) and bool(status)
    is_completed = has_status and status == _CLEAN_DOC_STATUS
    bad_pages: list[str] = []
    valid_pages: set[int] = set()
    pages_dir = doc_dir / "pages"
    if pages_dir.is_dir():
        for sidecar in page_sidecar_paths(pages_dir):
            rec = _read_json(sidecar)
            if (
                not isinstance(rec, dict)
                or not rec
                or ("status" not in rec and rec.get("audit_passed") is not True)
            ):
                bad_pages.append(sidecar.stem)
                continue
            file_num = _canonical_sidecar_page_num(sidecar)
            page_status = rec.get("status")
            failure_mode = rec.get("failure_mode")
            audit_passed = rec.get("audit_passed")
            is_provisional = "terminal" in rec and rec["terminal"] is not True
            is_bad_status = isinstance(page_status, str) and page_status in _BAD_PAGE_STATUSES
            is_bad_failure_mode = failure_mode is not None and (
                not isinstance(failure_mode, str) or failure_mode != _CLEAN_FAILURE_MODE
            )
            has_identity_mismatch = _has_recorded_page_mismatch(rec, file_num)
            if (
                (is_completed and file_num is None)
                or is_bad_status
                or is_bad_failure_mode
                or audit_passed is False
                or is_provisional
                or has_identity_mismatch
            ):
                bad_pages.append(sidecar.stem)
                continue
            if (
                file_num is not None
                and page_status == _CLEAN_PAGE_STATUS
                and isinstance(failure_mode, str)
                and failure_mode == _CLEAN_FAILURE_MODE
                and audit_passed is True
            ):
                valid_pages.add(file_num)
    missing_pages = False
    if is_completed:
        page_count = meta.get("pages") if isinstance(meta, dict) else None
        if type(page_count) is not int or page_count < 1:
            missing_pages = True
        else:
            missing_pages = sum(1 for n in valid_pages if 1 <= n <= page_count) != page_count
    trust_unverified = _has_tables_trust_issue(doc_dir)
    marker = (doc_dir / UNVERIFIED_MARKER).exists()
    if (
        marker
        or bad_pages
        or trust_unverified
        or missing_pages
        or (has_status and status != _CLEAN_DOC_STATUS)
    ):
        state = UNVERIFIED
    elif has_status:
        state = VERIFIED
    else:
        state = UNKNOWN
    return {
        "status": status if has_status else UNKNOWN,
        "state": state,
        "marker": marker,
        "bad_pages": bad_pages,
    }


_TABLE_COUNT_KEYS = ("shipped_text", "verified_text", "unverified_text", "withheld")


def doc_tables(
    doc_dir: Path, metadata_name: str = METADATA_FILENAME
) -> dict[str, int | None] | None:
    """Readable-table counts for one processed document (GH-993), or ``None``.

    Read from the ``tables`` block the pipeline wrote into ``metadata.json``; a document
    processed before that block existed is derived from its page sidecars with the same
    function the pipeline uses. ``None`` means not recorded, never zero.
    """
    meta = _read_json(doc_dir / metadata_name)
    block = meta.get("tables") if isinstance(meta, dict) else None
    if isinstance(block, dict) and all(isinstance(block.get(k), int) for k in _TABLE_COUNT_KEYS):
        return {k: block[k] for k in _TABLE_COUNT_KEYS}
    from socr.core.table_counts import count_from_sidecars

    counts = count_from_sidecars(doc_dir)
    return counts.to_dict() if counts is not None else None


def staged_stems(cfg: LibraryConfig) -> list[str]:
    if not cfg.staging_dir.is_dir():
        return []
    return sorted(
        d.name
        for d in cfg.staging_dir.iterdir()
        if d.is_dir() and has_installable_text(cfg, d, d.name)
    )


# --- index --------------------------------------------------------------


def _atomic_write(path: Path, content: str) -> None:
    """Unique temp file in the same dir, fsync, then rename over the target."""
    _mkdir_durable(path.parent)
    if path.is_symlink():
        raise LibraryError(f"refusing to write through a symlink: {path}")
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        if tmp.is_symlink() or path.is_symlink():
            raise LibraryError(f"refusing to write through a symlink: {path}")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _fsync_dir(path.parent)


def _lines(items: list[str]) -> str:
    return "".join(f"{i}\n" for i in items)


def _read_entries(path: Path) -> set[str]:
    """Entries of the curated list. Absent is empty; unreadable ABORTS the refresh."""
    if path.is_symlink():
        raise LibraryError(
            f"refusing to read the curated list through a symlink: {path}; "
            "index refresh aborted, nothing written"
        )
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return set()
    except (OSError, UnicodeDecodeError) as e:
        raise LibraryError(
            f"cannot read the curated list {path} ({e}); index refresh aborted, nothing written"
        ) from None
    return {ln.strip() for ln in text.splitlines() if ln.strip()}


def refresh_index(cfg: LibraryConfig, processed: frozenset[str] = frozenset()) -> dict[str, Any]:
    """Rewrite the index files.

    ``processed`` are stems whose text dir socr itself wrote in this run. The
    unverified list is curated by hand as well: it is the UNION of the existing
    file and the newly computed entries, and a stem leaves it only when it is in
    ``processed`` and came out ``verified``.
    """
    # Preflight every index path BEFORE the first write: a symlinked target would
    # otherwise be discovered after documents/missing_text were already rewritten.
    for index_path in (cfg.documents, cfg.missing_text, cfg.unverified, cfg.manifest):
        if index_path.is_symlink():
            raise LibraryError(
                f"refusing to write through a symlink: {index_path}; "
                "index refresh aborted, nothing written"
            )
    pdfs = list_pdfs(cfg)
    stems = sorted({p.stem for p in pdfs})
    awaiting = set(staged_stems(cfg))
    manifest: dict[str, Any] = {}
    missing: list[str] = []
    computed: set[str] = set()
    cleared: set[str] = set()
    table_docs: list[dict[str, int]] = []
    tables_unknown = 0
    for stem in stems:
        if not has_text(cfg, stem):
            missing.append(stem)
            tables_unknown += 1  # no text yet: its tables are not counted, so not known
            manifest[stem] = {"status": "missing_text", "awaiting_approval": stem in awaiting}
            continue
        info = doc_status(cfg, cfg.text_doc_dir(stem))
        try:
            tables = doc_tables(cfg.text_doc_dir(stem), cfg.metadata)
        except Exception:
            # One malformed sidecar must not abort the index refresh; the document is
            # simply unknown.
            tables = None
        # Totals are over documents whose four counts are all known; every other
        # document is counted as unknown rather than summed from partial evidence.
        if tables is not None and all(tables[k] is not None for k in _TABLE_COUNT_KEYS):
            table_docs.append(tables)
        else:
            tables_unknown += 1
        if info["state"] == UNVERIFIED:
            computed.add(stem)
        elif info["state"] == VERIFIED and stem in processed:
            cleared.add(stem)
        manifest[stem] = {
            "status": info["status"],
            "state": info["state"],
            "bad_pages": info["bad_pages"],
            "awaiting_approval": stem in awaiting,
            "tables": tables,
        }
    unverified = sorted((_read_entries(cfg.unverified) - cleared) | computed)
    for stem in unverified:
        if stem in manifest and manifest[stem].get("state") != UNVERIFIED:
            manifest[stem]["curated_unverified"] = True
    _atomic_write(cfg.documents, _lines([str(p.resolve()) for p in pdfs]))
    _atomic_write(cfg.missing_text, _lines(missing))
    _atomic_write(cfg.unverified, _lines(unverified))
    _atomic_write(
        cfg.manifest,
        json.dumps({"documents": manifest}, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
    )
    return {
        "documents": len(pdfs),
        "missing_text": missing,
        "unverified": unverified,
        "tables": {k: sum(d[k] for d in table_docs) for k in _TABLE_COUNT_KEYS},
        "tables_recorded_documents": len(table_docs),
        "tables_unknown_documents": tables_unknown,
    }


# --- locking, preflight --------------------------------------------------


@contextmanager
def library_lock(cfg: LibraryConfig):
    """Exclusive lock for the whole run (flock: released by the OS if we crash)."""
    _mkdir_durable(cfg.index_dir)
    path = cfg.index_dir / LOCK_NAME
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    except OSError as e:
        raise LibraryError(f"cannot open lock file {path}: {e}") from None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise LibraryError(
                f"another 'socr library' run holds {path}; wait for it to finish"
            ) from None
        yield
    finally:
        os.close(fd)


def check_stem_collisions(cfg: LibraryConfig) -> None:
    """Refuse when two PDFs map to the same stem, case-insensitively."""
    by_stem: dict[str, list[str]] = {}
    for pdf in list_pdfs(cfg):
        by_stem.setdefault(pdf.stem.casefold(), []).append(pdf.name)
    clashes = sorted(sorted(v) for v in by_stem.values() if len(v) > 1)
    if clashes:
        listing = "; ".join(" / ".join(c) for c in clashes)
        raise LibraryError(
            f"PDFs collide on the same stem (compared case-insensitively): {listing}. "
            "Rename one; nothing was processed."
        )


# --- processing ---------------------------------------------------------

#: ``process(pdf, out_root)``: runs one PDF through the pipeline into ``out_root``,
#: producing ``out_root/<stem>/<stem>.md``. The CLI passes the same
#: ``UnifiedPipeline.process`` that ``socr batch`` uses.
ProcessFn = Callable[[Path, Path], Any]

INSTALLED, FAILED, BLOCKED = "installed", "failed", "blocked"


_RENAME_EXCL_DARWIN = 0x4  # <stdio.h> RENAME_EXCL
_RENAME_NOREPLACE_LINUX = 1  # <linux/fs.h> RENAME_NOREPLACE
_AT_FDCWD = -100


def _native_noreplace() -> Callable[[bytes, bytes], int] | None:
    """The OS primitive for an atomic no-replace rename, or None on this platform.

    macOS ``renamex_np(RENAME_EXCL)``, Linux ``renameat2(RENAME_NOREPLACE)``. The
    check and the rename are one kernel operation, so a target created at any
    moment (even an empty directory, which plain rename() would replace) wins.
    """
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if hasattr(libc, "renamex_np"):
            return lambda s, d: libc.renamex_np(s, d, _RENAME_EXCL_DARWIN)
        if hasattr(libc, "renameat2"):
            return lambda s, d: libc.renameat2(_AT_FDCWD, s, _AT_FDCWD, d, _RENAME_NOREPLACE_LINUX)
    except OSError:
        pass
    return None


#: errno values that mean "this filesystem/kernel lacks the primitive". EINVAL is
#: NOT here: on macOS it also means a bad path or flag, so it needs a probe.
_UNSUPPORTED_ERRNOS = frozenset({errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS})


def _primitive_works_in(native: Callable[[bytes, bytes], int], parent: Path) -> bool:
    """One-time probe in ``parent``: does the primitive work on this filesystem?

    Renames a scratch directory onto a fresh name inside ``parent``. Success proves
    the primitive is supported here, so an EINVAL on the real call was about the
    real arguments and must be raised, not papered over. Returns False only when
    the probe's own errno is ENOTSUP/EOPNOTSUPP/ENOSYS/EINVAL; any other probe
    failure raises.
    """
    probe = Path(tempfile.mkdtemp(dir=parent, prefix=".noreplace-probe."))
    a, b = probe / "a", probe / "b"
    try:
        a.mkdir()
        if native(os.fsencode(a), os.fsencode(b)) == 0:
            return True
        err = ctypes.get_errno()
        if err in _UNSUPPORTED_ERRNOS or err == errno.EINVAL:
            return False  # the probe itself says: unsupported here
        # EIO, EACCES, ...: the probe proved nothing; do not fall back on a guess.
        raise OSError(err, os.strerror(err), str(a))
    finally:
        for p in (a, b, probe):
            try:
                os.rmdir(p)  # our own empty scratch dirs only
            except OSError:
                pass


def _mkdir_durable(path: Path) -> None:
    """mkdir -p, fsyncing the PARENT of every directory this call creates."""
    missing = []
    p = path
    while not p.exists():
        missing.append(p)
        p = p.parent
    for d in reversed(missing):
        d.mkdir(exist_ok=True)
        _fsync_dir(d.parent)


def _rename_noreplace(src: Path, dst: Path) -> None:
    """Rename a directory atomically, refusing to touch an existing target.

    Uses the kernel primitive where available. Only on a platform (or filesystem)
    without it does it fall back to check-then-rename, which is safe solely under
    ``library_lock`` against other socr runs, not against other programs.
    """
    native = _native_noreplace()
    if native is not None:
        if native(os.fsencode(src), os.fsencode(dst)) == 0:
            return
        err = ctypes.get_errno()
        if err == errno.EEXIST or err == errno.ENOTEMPTY:
            raise LibraryError(f"refusing to replace existing {dst}")
        unsupported = err in _UNSUPPORTED_ERRNOS or (
            err == errno.EINVAL and not _primitive_works_in(native, dst.parent)
        )
        if not unsupported:
            raise OSError(err, os.strerror(err), str(src))
        # filesystem without the flag: fall through to the guarded fallback
    if os.path.lexists(dst):
        raise LibraryError(f"refusing to replace existing {dst}")
    os.rename(src, dst)


def _fsync_dir(path: Path) -> None:
    """fsync a directory so a rename or create inside it survives a crash."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _rename_durable(src: Path, dst: Path) -> None:
    """No-replace rename, then fsync the parent dir(s) involved."""
    _rename_noreplace(src, dst)
    _fsync_dir(dst.parent)
    if src.parent != dst.parent:
        _fsync_dir(src.parent)


#: The document status that means socr could not read the input at all
#: (``ocr_output_contract.Status.FAILED``). Such a run is never installed.
_FAILED_DOC_STATUS = "failed"


def has_installable_text(cfg: LibraryConfig, doc_dir: Path, stem: str) -> bool:
    """Does *doc_dir* hold text worth installing, as opposed to a record of a failure?

    THE one gate, because three call sites asked this question in three places and a fix
    applied to one of them left the other two open. ``install_staged``, ``staged_stems`` and
    ``check_promote`` all used to test ``markdown_path(...).is_file()`` alone, which until
    #1145 slice 2 doubled as "socr got something out of this document": an unreadable PDF
    produced no markdown at all. Slice 2 gives such a document a one-line
    ``[document failed: …]`` stub so the failure is VISIBLE, which satisfied the file test
    at every one of those sites. Fixing ``install_staged`` alone left ``--promote`` able to
    ARCHIVE the real ``text/<stem>/`` and install the stub over it, after the CLI had
    invited exactly that with "awaiting approval".

    Two conditions, and both are needed. The file must exist -- unchanged. And the recorded
    status must not be ``failed``: read from what the pipeline WROTE, never inferred from
    what is on disk, which is the mistake this function exists to stop being repeated. Only
    an exact ``failed`` is refused, so a ``partial`` run that produced real text still
    installs (the library's own rule: best available text, listed unverified), and a legacy
    run with no status at all is unaffected.
    """
    md = cfg.markdown_path(doc_dir, stem)
    if not md.is_file():
        return False
    meta = _read_json(doc_dir / cfg.metadata)
    recorded = meta.get("status") if isinstance(meta, dict) else None
    if isinstance(recorded, str) and recorded == _FAILED_DOC_STATUS:
        return False
    # Defence in depth, and not redundant: the status above is the PRIMARY evidence, but it
    # lives in a different file from the markdown and the two writes cannot be atomic. A
    # process killed between them, or a metadata write that failed (the pipeline swallows
    # that exception by design, because a metadata write must never lose OCR output), leaves
    # the stub on disk with no ``failed`` status beside it -- and then the status check alone
    # installs it. So the CONTENT is also read: a file that is nothing but a
    # ``[document failed: …]`` line is a record of a failure whatever the metadata says.
    #
    # Whole-content ``fullmatch``, so a real document that merely quotes such a line is
    # untouched, and an unreadable file answers True here (it is not recognisably a stub) so
    # that doubt never silently withholds a document that may have real text.
    return not _is_document_failure_stub(md)


def blocked_reason(cfg: LibraryConfig, stem: str) -> str:
    """Why ``pending_pdfs`` blocked *stem*, in words that match what is on disk.

    #1145: the CLI said "text directory exists without <stem>.md" for every blocked stem,
    which was true while the only way to be blocked was a missing file. Since the gate also
    refuses a document whose markdown is a ``[document failed: …]`` mark, that message
    asserted the file was absent when it was sitting right there -- and sent the reader
    looking for the wrong problem.
    """
    doc_dir = cfg.text_doc_dir(stem)
    md = cfg.markdown_path(doc_dir, stem)
    if not md.is_file():
        return f"text directory exists without {cfg.markdown.format(stem=stem)}"
    if _is_document_failure_stub(md):
        return (
            f"{cfg.markdown.format(stem=stem)} is a document-failure mark, not text "
            f"(socr could not read the PDF)"
        )
    meta = _read_json(doc_dir / cfg.metadata)
    recorded = meta.get("status") if isinstance(meta, dict) else None
    if isinstance(recorded, str) and recorded == _FAILED_DOC_STATUS:
        return f"its run recorded status={recorded}, so its markdown is not trusted text"
    return "its text directory is incomplete"


def _is_document_failure_stub(md: Path) -> bool:
    """Is *md* nothing but a ``[document failed: …]`` mark?

    The recogniser is the pipeline's grammar, imported rather than restated: two copies of a
    mark shape in two packages is how an emitter and a reader come to disagree, which is the
    whole reason #1145 moved the page grammar into ``core/marks``.
    """
    from socr.core.marks import DOCUMENT_FAILED_MARK_RE

    try:
        body = md.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return False
    return bool(body) and DOCUMENT_FAILED_MARK_RE.fullmatch(body) is not None


def install_staged(cfg: LibraryConfig, stem: str) -> Path:
    """Move a finished staged document into text/. Never replaces an existing dir.

    Two gates, and the second exists because the first stopped being sufficient. Until
    #1145 slice 2 an unreadable PDF produced no markdown at all, so "a markdown file is
    here" doubled as "socr got something out of this document": install raised, the stem
    stayed in ``missing_text``, and the next run re-queued it. Slice 2 gives such a document
    a one-line ``[document failed: …]`` stub so the failure is VISIBLE -- which satisfied
    the file check and installed the document, reported it as Installed, dropped it out of
    ``pending_pdfs`` for ever and filed it under ``unverified`` beside documents that do
    have text.

    So the status is read from what the pipeline RECORDED, not inferred from what exists on
    disk. A ``failed`` record is refused here exactly as a missing file was, which keeps the
    stem in ``missing_text`` and re-queued, which is the behaviour the stub must not change.
    """
    src = cfg.staging_dir / stem
    dst = cfg.text_doc_dir(stem)
    if not has_installable_text(cfg, src, stem):
        raise LibraryError(
            f"{src} has no installable {cfg.markdown.format(stem=stem)}; not installed "
            f"(absent, or its markdown is a failure mark rather than text)"
        )
    _mkdir_durable(cfg.text_dir)
    _rename_durable(src, dst)
    return dst


def process_new(
    cfg: LibraryConfig, process: ProcessFn, pdfs: list[Path]
) -> list[tuple[str, str, Any]]:
    """Process each new PDF into staging, then move it into text/ if it produced markdown.

    Returns (stem, state, detail) with state INSTALLED / FAILED / BLOCKED. A crash or
    exception in one paper leaves its leftovers in staging and never touches text/.
    A run that finishes with status partial/failed but produced markdown IS
    installed (best available text); the index lists it as unverified.
    """
    out: list[tuple[str, str, Any]] = []
    for pdf in pdfs:
        stem = pdf.stem
        # NEVER-OVERWRITE guard, re-checked immediately before processing.
        if cfg.text_doc_dir(stem).exists():
            raise LibraryError(
                f"refusing to write into existing text directory {cfg.text_doc_dir(stem)}"
            )
        if (cfg.staging_dir / stem).exists():
            out.append((stem, BLOCKED, f"leftovers in {cfg.staging_dir / stem}; inspect them"))
            continue
        try:
            result = process(pdf, cfg.staging_dir)
        except Exception as e:  # leftovers stay in staging
            out.append((stem, FAILED, f"{type(e).__name__}: {e}"))
            continue
        try:
            install_staged(cfg, stem)
        except LibraryError as e:
            out.append((stem, FAILED, str(e)))
            continue
        out.append((stem, INSTALLED, result))
    return out


def _journal_rolls_forward_staged(cfg: LibraryConfig, stem: str) -> bool:
    """Read-only: would ``recover_promotion`` install ``staging/stem`` (roll forward)?"""
    try:
        j = json.loads(_journal_path(cfg).read_text(encoding="utf-8"))
        target, staged = Path(j["target"]), Path(j["staged"])
        archived = Path(j["archived"]) if j.get("archived") else None
    except (OSError, ValueError, KeyError, TypeError):
        return False
    if j.get("stem") != stem or staged != cfg.staging_dir / stem:
        return False
    if target != cfg.text_doc_dir(stem):
        return False
    if os.path.lexists(target) or not os.path.lexists(staged):
        return False
    return archived is None or os.path.lexists(archived)


def check_rerun(cfg: LibraryConfig, stem: str, *, after_recovery: bool = False) -> Path:
    """The refusals of ``rerun`` without running it; returns the PDF. Read-only.

    ``after_recovery`` (dry-run only) evaluates the staging check as the live run
    would see it once ``recover_promotion`` has rolled a journaled promotion forward.
    """
    _stem(stem)
    pdf = next((p for p in list_pdfs(cfg) if p.stem == stem), None)
    if pdf is None:
        raise LibraryError(f"no PDF with stem {stem!r} under {cfg.pdf_dir}")
    staged = cfg.staging_dir / stem
    rolled = after_recovery and _journal_rolls_forward_staged(cfg, stem)
    if os.path.lexists(staged) and not rolled:
        raise LibraryError(
            f"{staged} already exists: promote it (--promote {stem}) or move it aside; "
            "a staged run is never overwritten"
        )
    return pdf


def rerun(cfg: LibraryConfig, process: ProcessFn, stem: str) -> Any:
    pdf = check_rerun(cfg, stem)
    return process(pdf, cfg.staging_dir)


# --- promotion, with a crash journal ---------------------------------------


def _journal_path(cfg: LibraryConfig) -> Path:
    return cfg.index_dir / JOURNAL_NAME


def recover_promotion(cfg: LibraryConfig) -> str | None:
    """Finish an interrupted promotion before anything else. Call under the lock.

    The journal is written before the two renames and removed after. Recovery
    rolls FORWARD so the live text dir is never left absent. Returns a message
    when it acted, None when there was no journal.
    """
    jp = _journal_path(cfg)
    if not os.path.lexists(jp):
        return None
    try:
        j = json.loads(jp.read_text(encoding="utf-8"))
        target, staged = Path(j["target"]), Path(j["staged"])
        archived = Path(j["archived"]) if j.get("archived") else None
        stem = j["stem"]
        if not isinstance(stem, str):
            raise TypeError("stem")
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise LibraryError(f"unreadable promotion journal {jp} ({e}); resolve it by hand") from None

    def refuse(why: str) -> LibraryError:
        return LibraryError(
            f"promotion journal {jp} {why}; nothing was touched, resolve it by hand"
        )

    # Never act on a path the CURRENT config does not own.
    named = [("target", target, cfg.text_dir), ("staged", staged, cfg.staging_dir)]
    if archived is not None:
        named.append(("archived", archived, cfg.archive_dir))
    for label, path, allowed in named:
        if path.is_symlink():
            raise refuse(f"names {label} {path}, which is a symlink")
        if not path.resolve().is_relative_to(allowed.resolve()) or path.parent.resolve() != (
            allowed.resolve()
        ):
            raise refuse(f"names {label} {path}, which is not directly inside {allowed}")
    if target.name != stem or staged.name != stem:
        raise refuse("names paths that do not match its stem")
    t, s = os.path.lexists(target), os.path.lexists(staged)
    # #1145: deliberately the FILE check, not ``has_installable_text``. This is crash
    # recovery finishing a promote that was already approved and begun, and the journal says
    # the rename is half done. The question here is "is the staged dir intact enough to
    # finish", not "should this be promoted" -- that was decided by ``check_promote`` before
    # the journal was written. Refusing on status mid-recovery could leave the library with
    # the target absent and the staged dir refused, which is no text dir at all: strictly
    # worse than finishing a rename whose approval is on record.
    if s and not cfg.markdown_path(staged, stem).is_file():
        raise refuse(f"names a staged dir {staged} without {cfg.markdown.format(stem=stem)}")
    a = archived is not None and os.path.lexists(archived)
    if s and not t and (a or archived is None):
        _mkdir_durable(cfg.text_dir)  # the crash may have preceded promote's own mkdir
        _rename_durable(staged, target)  # the interrupted step: finish it
        if archived is not None and cfg.archive_dir.is_dir():
            # The archive rename may still be only in page cache; make it durable
            # before the journal that vouches for it goes.
            _fsync_dir(cfg.archive_dir)
        msg = f"recovered interrupted promotion of {j.get('stem')}: installed {target}"
    elif s and t and a is False and archived is not None:
        msg = f"discarded journal of a promotion that had not started ({j.get('stem')})"
    elif t and not s:
        # The renames may not have reached disk before the crash: make every
        # directory they touched durable BEFORE the journal that vouches for them goes.
        for d in (cfg.text_dir, cfg.staging_dir, cfg.archive_dir):
            if d.is_dir():
                _fsync_dir(d)
        msg = f"promotion of {j.get('stem')} had completed; cleared its journal"
    else:
        raise LibraryError(
            f"promotion journal {jp} does not match the disk (target={t}, staged={s}, "
            f"archived={a}); resolve it by hand"
        )
    jp.unlink()
    _fsync_dir(cfg.index_dir)
    return msg


def check_promote(cfg: LibraryConfig, stem: str) -> Path:
    """The refusals of ``promote`` without promoting; returns the staged dir. Read-only."""
    _stem(stem)
    staged = cfg.staging_dir / stem
    if not (staged.is_dir() and has_installable_text(cfg, staged, stem)):
        raise LibraryError(f"nothing staged for {stem!r} under {cfg.staging_dir}")
    return staged


def promote(cfg: LibraryConfig, stem: str, now: datetime | None = None) -> tuple[Path | None, Path]:
    """Archive the current text dir under a dated name, then install the staged one.

    Call under ``library_lock`` after ``recover_promotion``. Both steps are renames
    (nothing is deleted) bracketed by a journal so a crash between them is
    finished by the next run instead of leaving the text dir absent.
    """
    staged = check_promote(cfg, stem)
    target = cfg.text_doc_dir(stem)
    archived: Path | None = None
    if target.exists():
        stamp = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d")
        archived = cfg.archive_dir / f"{stem}.{stamp}"
        n = 1
        while os.path.lexists(archived):
            n += 1
            archived = cfg.archive_dir / f"{stem}.{stamp}.{n}"
        _mkdir_durable(cfg.archive_dir)
    _atomic_write(
        _journal_path(cfg),
        json.dumps(
            {
                "stem": stem,
                "target": str(target),
                "staged": str(staged),
                "archived": str(archived) if archived else None,
            }
        ),
    )
    # The journal (file and directory entry) is durable before the first rename.
    if archived is not None:
        _rename_durable(target, archived)
    _mkdir_durable(cfg.text_dir)
    _rename_durable(staged, target)
    # Only now, with both renames durable, drop the journal and make that durable.
    _journal_path(cfg).unlink()
    _fsync_dir(cfg.index_dir)
    return archived, target
