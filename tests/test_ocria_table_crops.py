"""Hermetic unit tests for OCRiaEngine and table-crop two-reader verification.

Covers:
  * ``OCRiaEngine`` Ollama HTTP ``/api/chat`` (honouring ``OLLAMA_HOST``,
    ``think=False``, ``temperature=0``, chart-forbidding system prompt) and
    OpenAI-compatible vLLM mode (``OCRIA_BASE_URL``).
  * ``filter_chart_overlapping_boxes`` dropping mis-cropped charts while keeping
    genuine tables.
  * ``normalize_html_table_for_comparison`` stripping page furniture and
    deduplicating repeated colspan year headers ONLY in leading pure header rows
    without ever weakening data rows, minus signs, decimals, or cell counts.
  * ``verify_table_crop_two_readers`` requiring bidirectional agreement and
    failing closed on single-digit swaps, sign flips, truncation, unclosed HTML,
    or reader errors.

100% synthetic and hermetic — no live Ollama, no network, no external paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest

import socr
from socr.engines.ocria import (
    DEFAULT_OCRIA_MODEL,
    OCRIA_API_KEY_ENV,
    OCRIA_BASE_URL_ENV,
    OCRIA_MODEL_ENV,
    OCRIA_SECOND_READER_API_KEY_ENV,
    OCRIA_TABLE_NO_CHART_PROMPT,
    OCRiaConfig,
    OCRiaEngine,
    _encode_image_bytes,
)
from socr.tables.crop_ocr import (
    CropAgreementResult,
    TwoReaderCropTableReader,
    filter_chart_overlapping_boxes,
    normalize_html_table_for_comparison,
    verify_table_crop_two_readers,
)
from socr.tables.second_reader import row_numbers

# Minimal valid 1x1 PNG bytes for hermetic image tests.
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


@pytest.fixture(autouse=True)
def _clear_ocria_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests hermetic even when OCRIA_* vars are set in the caller shell."""
    for env_var in (
        OCRIA_MODEL_ENV,
        OCRIA_BASE_URL_ENV,
        OCRIA_API_KEY_ENV,
        OCRIA_SECOND_READER_API_KEY_ENV,
    ):
        monkeypatch.delenv(env_var, raising=False)


def test_loaded_socr_is_this_checkout() -> None:
    assert Path(socr.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1] / "src")


# ---------------------------------------------------------------------------
# 1. OCRiaEngine — Ollama + vLLM transport, OLLAMA_HOST, think=False
# ---------------------------------------------------------------------------


class _FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            req = httpx.Request("POST", "http://test/api")
            resp = httpx.Response(self.status_code, request=req)
            raise httpx.HTTPStatusError("err", request=req, response=resp)

    def json(self) -> dict:
        return self._payload


def test_ocria_ollama_honors_ollama_host_and_sends_think_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(OCRIA_BASE_URL_ENV, raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "gpu-box.internal:11435")

    crop = tmp_path / "crop.png"
    crop.write_bytes(_TINY_PNG)

    captured: dict = {}

    def _fake_post(url: str, *, json: dict, timeout: float, **kwargs) -> _FakeResponse:
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return _FakeResponse(
            {
                "message": {"content": "<table><tr><th>Item</th><th>2000</th></tr></table>"},
                "done_reason": "stop",
            }
        )

    monkeypatch.setattr(httpx, "post", _fake_post)

    engine = OCRiaEngine()
    assert engine.backend == "ollama"
    assert engine.model == DEFAULT_OCRIA_MODEL
    assert engine.resolved_ollama_host() == "http://gpu-box.internal:11435"

    text, finish = engine.read_image(crop)
    assert finish == "stop"
    assert "<table>" in text
    assert captured["url"] == "http://gpu-box.internal:11435/api/chat"
    assert "localhost" not in captured["url"]
    assert captured["json"]["model"] == DEFAULT_OCRIA_MODEL
    assert captured["json"]["stream"] is False
    assert captured["json"]["think"] is False
    assert captured["json"]["options"]["temperature"] == 0.0
    sys_prompt = captured["json"]["messages"][0]["content"]
    assert "NEVER convert a chart" in sys_prompt
    assert "<table>" in sys_prompt
    assert len(captured["json"]["messages"][1]["images"]) == 1


def test_ocria_vllm_mode_uses_ocria_base_url_and_openai_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(OCRIA_BASE_URL_ENV, "http://h200-node:8000/v1/")
    monkeypatch.setenv("OCRIA_API_KEY", "test-cluster-key")

    crop = tmp_path / "crop.png"
    crop.write_bytes(_TINY_PNG)

    captured: dict = {}

    def _fake_post(
        url: str, *, headers: dict, json: dict, timeout: float, **kwargs
    ) -> _FakeResponse:
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return _FakeResponse(
            {
                "choices": [
                    {
                        "message": {"content": "<table><tr><td>GDP</td><td>2.4</td></tr></table>"},
                        "finish_reason": "length",
                    }
                ]
            }
        )

    monkeypatch.setattr(httpx, "post", _fake_post)

    engine = OCRiaEngine()
    assert engine.backend == "vllm"
    assert engine.endpoint_url() == "http://h200-node:8000/v1/chat/completions"

    text, finish = engine.read_image(crop)
    assert finish == "length"
    assert "2.4" in text
    assert captured["url"] == "http://h200-node:8000/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer test-cluster-key"
    assert captured["json"]["temperature"] == 0.0
    assert captured["json"]["messages"][0]["content"] == OCRIA_TABLE_NO_CHART_PROMPT
    user_parts = captured["json"]["messages"][1]["content"]
    assert user_parts[0]["type"] == "image_url"
    assert user_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_ocria_is_available_checks_ollama_tags_and_vllm_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(OCRIA_BASE_URL_ENV, raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "http://10.0.0.9:11434")
    monkeypatch.setattr("socr.engines.ocria.host_reachable", lambda host: True)
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, **kw: _FakeResponse({"models": [{"name": DEFAULT_OCRIA_MODEL}]}),
    )
    assert OCRiaEngine().is_available() is True

    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, **kw: _FakeResponse({"models": [{"name": "glm-ocr:latest"}]}),
    )
    assert OCRiaEngine(model="glm-ocr").is_available() is True

    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, **kw: _FakeResponse({"models": [{"name": "other-model:latest"}]}),
    )
    assert OCRiaEngine().is_available() is False

    vllm_engine = OCRiaEngine(OCRiaConfig(base_url="http://h200-node:8000/v1"))
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, **kw: _FakeResponse({"data": [{"id": DEFAULT_OCRIA_MODEL}]}, 200),
    )
    assert vllm_engine.is_available() is True
    monkeypatch.setattr(httpx, "get", lambda url, **kw: _FakeResponse({"data": []}, 200))
    assert vllm_engine.is_available() is False
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, **kw: _FakeResponse({"data": [{"id": "different-model"}]}, 200),
    )
    assert vllm_engine.is_available() is False
    monkeypatch.setattr(httpx, "get", lambda url, **kw: _FakeResponse({}, 503))
    assert vllm_engine.is_available() is False


def test_ocria_encode_image_bytes_detects_magic_types_and_rejects_unknown() -> None:
    assert _encode_image_bytes(_TINY_PNG)[1] == "image/png"
    assert _encode_image_bytes(b"\xff\xd8\xff\xe0dummy")[1] == "image/jpeg"
    assert _encode_image_bytes(b"RIFF\x00\x00\x00\x00WEBPdummy")[1] == "image/webp"
    assert _encode_image_bytes(b"GIF89adummy")[1] == "image/gif"
    with pytest.raises(ValueError, match="Unsupported raw image format"):
        _encode_image_bytes(b"not-an-image")


def test_ocria_posts_enforce_total_wall_clock_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both Ollama and vLLM POSTs must run through ``call_with_total_deadline``."""
    from socr.engines import ocria as ocria_mod

    crop = tmp_path / "crop.png"
    crop.write_bytes(_TINY_PNG)
    deadlines: list[tuple[float, str]] = []

    def _spy_deadline(fn, timeout: float, *, label: str = ""):
        deadlines.append((timeout, label))
        return fn()

    monkeypatch.setattr(ocria_mod, "call_with_total_deadline", _spy_deadline)
    monkeypatch.setattr(
        httpx,
        "post",
        lambda url, **kw: _FakeResponse(
            {
                "message": {"content": "<table><tr><td>1.0</td></tr></table>"},
                "done_reason": "stop",
                "choices": [
                    {
                        "message": {"content": "<table><tr><td>1.0</td></tr></table>"},
                        "finish_reason": "stop",
                    }
                ],
            }
        ),
    )
    OCRiaEngine(timeout=42.0).read_image(crop)
    OCRiaEngine(base_url="http://h200-node:8000/v1", timeout=55.0).read_image(crop)
    assert len(deadlines) == 2
    assert deadlines[0][0] == 42.0 and "ollama" in deadlines[0][1]
    assert deadlines[1][0] == 55.0 and "vllm" in deadlines[1][1]


# ---------------------------------------------------------------------------
# 2. filter_chart_overlapping_boxes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BoxWrapper:
    label: str
    bbox: tuple[float, float, float, float]


def test_filter_chart_overlapping_boxes_drops_chart_miscrops_and_keeps_tables() -> None:
    chart_box = (100.0, 500.0, 900.0, 1200.0)
    genuine_table = (100.0, 100.0, 900.0, 450.0)
    slight_border_touch = (100.0, 480.0, 900.0, 505.0)  # tiny overlap with chart top
    chart_as_table = (120.0, 520.0, 880.0, 1180.0)  # full chart mis-cropped as table
    subplot_inside_chart = (150.0, 550.0, 400.0, 750.0)  # low IoU vs huge chart, 100% covered!
    zero_area = (200.0, 200.0, 200.0, 400.0)

    kept = filter_chart_overlapping_boxes(
        [genuine_table, slight_border_touch, chart_as_table, subplot_inside_chart, zero_area],
        [chart_box],
    )
    assert kept == [genuine_table, slight_border_touch]


def test_filter_chart_overlapping_boxes_preserves_wrapper_objects_and_thresholds() -> None:
    t_real = _BoxWrapper("t_real", (0.0, 0.0, 200.0, 100.0))
    t_chart = _BoxWrapper("t_chart", (0.0, 200.0, 200.0, 300.0))
    chart = _BoxWrapper("chart", (0.0, 220.0, 200.0, 320.0))  # 80% cover of t_chart

    kept_default = filter_chart_overlapping_boxes([t_real, t_chart], [chart])
    assert kept_default == [t_real]

    # Raising thresholds above the overlap keeps both (proves thresholds are live).
    kept_relaxed = filter_chart_overlapping_boxes(
        [t_real, t_chart], [chart], max_iou=0.95, max_cover=0.95
    )
    assert kept_relaxed == [t_real, t_chart]


# ---------------------------------------------------------------------------
# 3. normalize_html_table_for_comparison
# ---------------------------------------------------------------------------


def test_normalize_strips_page_furniture_and_deduplicates_colspan_year_headers() -> None:
    raw_spanned = """\
```markdown
<page_header>II-14</page_header>
-5-
Some running title and chart axis ticks 1990 1995 2000

<table>
  <tr>
    <th>Measure</th>
    <th colspan="3">2000</th>
    <th colspan="2">2001</th>
  </tr>
  <tr>
    <th></th>
    <th>Q1</th><th>Q2</th><th>Q3</th>
    <th>Q1</th><th>Q2</th>
  </tr>
  <tr>
    <td>Real GDP</td>
    <td>1.6</td><td>-0.1</td><td>2.4</td>
    <td>3.1</td><td>0.0</td>
  </tr>
</table>
<page_footer>Confidential -5-</page_footer>
```"""
    raw_expanded = """\
<table>
  <tr>
    <th>Measure</th>
    <th>2000</th><th>2000</th><th>2000</th>
    <th>2001</th><th>2001</th>
  </tr>
  <tr>
    <th></th>
    <th>Q1</th><th>Q2</th><th>Q3</th>
    <th>Q1</th><th>Q2</th>
  </tr>
  <tr>
    <td>Real GDP</td>
    <td>1.6</td><td>-0.1</td><td>2.4</td>
    <td>3.1</td><td>0.0</td>
  </tr>
</table>"""

    norm_spanned = normalize_html_table_for_comparison(raw_spanned)
    norm_expanded = normalize_html_table_for_comparison(raw_expanded)

    assert "-5-" not in norm_spanned
    assert "II-14" not in norm_spanned
    assert "chart axis ticks" not in norm_spanned
    assert norm_spanned == norm_expanded
    # Exact column count preserved across every row (6 columns -> 7 pipes).
    for line in norm_expanded.splitlines():
        assert line.count("|") == 7


def test_normalize_deduplicates_year_month_header_and_preserves_data_rows() -> None:
    html_text = """\
<table>
  <tr>
    <th>Series</th>
    <th>1999 July</th><th>1999 Aug.</th><th>1999 Sept.</th>
    <th>2000 Jan.</th><th>2000 Feb.</th>
  </tr>
  <tr>
    <td>Index</td>
    <td>106.0</td><td>104.5</td><td>-0.2</td>
    <td>2000</td><td>2000</td>
  </tr>
  <tr>
    <td>Counts</td>
    <td>2000</td><td>2000</td><td>1999</td>
    <td>1999</td><td>1999</td>
  </tr>
</table>"""
    norm = normalize_html_table_for_comparison(html_text)
    lines = norm.splitlines()
    # Header row deduplicated consecutive year repeats while keeping months & cell counts.
    assert lines[0] == "| Series | 1999 July | Aug. | Sept. | 2000 Jan. | Feb. |"
    # Data rows are NEVER weakened — repeated 2000 / 1999 and -0.2 stay intact!
    assert lines[2] == "| Index | 106.0 | 104.5 | -0.2 | 2000 | 2000 |"
    assert lines[3] == "| Counts | 2000 | 2000 | 1999 | 1999 | 1999 |"


def test_normalize_preserves_non_consecutive_year_groups_in_headers() -> None:
    html_text = """\
<table>
  <tr>
    <th></th><th>1999</th><th>2000</th><th>Percent change</th>
    <th>1999</th><th>2000</th><th>Percent change</th>
  </tr>
  <tr>
    <td>Outlays</td><td>463.9</td><td>463.6</td><td>-0.1</td>
    <td>1699.7</td><td>1787.9</td><td>5.2</td>
  </tr>
</table>"""
    norm = normalize_html_table_for_comparison(html_text)
    header = norm.splitlines()[0]
    assert header.count("1999") == 2
    assert header.count("2000") == 2


def test_normalize_does_not_deduplicate_data_rows_or_continuation_tables_with_year_like_integers() -> (
    None
):
    """P0 silent-data-loss guard: ``<td>`` data rows — including first-row data
    in a headerless continuation table and empty-stub continuation rows — must
    NEVER have repeated 1800-2099 integers deduplicated."""
    # 1. Named data row directly under a <th> header.
    named_data_html = """\
<table>
  <tr><th>Category</th><th>A</th><th>B</th><th>C</th><th>D</th></tr>
  <tr><td>Total loans</td><td>1950</td><td>1950</td><td>2005</td><td>2005</td></tr>
  <tr><td>Real GDP</td><td>1.6</td><td>2.1</td><td>3.2</td><td>4.0</td></tr>
</table>"""
    norm = normalize_html_table_for_comparison(named_data_html)
    lines = norm.splitlines()
    assert lines[2] == "| Total loans | 1950 | 1950 | 2005 | 2005 |"
    assert lines[3] == "| Real GDP | 1.6 | 2.1 | 3.2 | 4.0 |"

    # 2. Headerless continuation table whose first row is <td> data (even 1-row).
    first_row_data_html = """\
<table>
  <tr><td>Total loans</td><td>1950</td><td>1950</td><td>2005</td><td>2005</td></tr>
</table>"""
    norm_first = normalize_html_table_for_comparison(first_row_data_html)
    assert norm_first.splitlines()[0] == "| Total loans | 1950 | 1950 | 2005 | 2005 |"

    # 3. Empty-stub <td> continuation row under a <thead> header.
    empty_stub_html = """\
<table>
  <thead><tr><th>Item</th><th>Banks</th><th>Thrifts</th><th>CUs</th></tr></thead>
  <tbody>
    <tr><td></td><td>1950</td><td>1950</td><td>2000</td></tr>
    <tr><td>Total</td><td>2000</td><td>2000</td><td>2000</td></tr>
  </tbody>
</table>"""
    norm_stub = normalize_html_table_for_comparison(empty_stub_html)
    stub_lines = norm_stub.splitlines()
    assert stub_lines[2] == "|  | 1950 | 1950 | 2000 |"
    assert stub_lines[3] == "| Total | 2000 | 2000 | 2000 |"


def test_normalize_leaves_unclosed_table_intact_to_fail_closed() -> None:
    truncated_html = "<table><tr><th>Item</th><th>2000</th></tr><tr><td>GDP</td><td>1.6"
    norm = normalize_html_table_for_comparison(truncated_html)
    assert "<table" in norm
    assert "</table>" not in norm


# ---------------------------------------------------------------------------
# 4. verify_table_crop_two_readers
# ---------------------------------------------------------------------------


class _StubReader:
    def __init__(
        self, model: str, output: str | Exception, finish_reason: str | None = "stop"
    ) -> None:
        self.model = model
        self._output = output
        self._finish = finish_reason

    def read_image(self, image: Path | str | bytes) -> tuple[str, str | None]:
        if isinstance(self._output, Exception):
            raise self._output
        return self._output, self._finish


_TABLE_A_HTML = """\
Table 1. Staff Forecast (percent change, annual rate)
<table>
  <tr><th>Category</th><th colspan="2">2000</th><th colspan="2">2001</th></tr>
  <tr><th></th><th>Q3</th><th>Q4</th><th>Q1</th><th>Q2</th></tr>
  <tr><td>PCE inflation</td><td>1.6</td><td>-0.1</td><td>2.3</td><td>0.4</td></tr>
  <tr><td>Core PCE</td><td>1.2</td><td>-0.3</td><td>1.9</td><td>0.2</td></tr>
</table>
Note: Seasonally adjusted.
"""

_TABLE_B_EXPANDED_HEADER_HTML = """\
<page_header>-11-</page_header>
<table>
  <tr><th>Category</th><th>2000</th><th>2000</th><th>2001</th><th>2001</th></tr>
  <tr><th></th><th>Q3</th><th>Q4</th><th>Q1</th><th>Q2</th></tr>
  <tr><td>PCE inflation</td><td>1.6</td><td>-0.1</td><td>2.3</td><td>0.4</td></tr>
  <tr><td>Core PCE</td><td>1.2</td><td>-0.3</td><td>1.9</td><td>0.2</td></tr>
</table>
"""


def test_two_readers_agree_when_only_furniture_and_spanned_headers_differ(tmp_path: Path) -> None:
    crop = tmp_path / "table.png"
    crop.write_bytes(_TINY_PNG)

    res = verify_table_crop_two_readers(
        crop,
        reader_a=_StubReader("llamaindex/ocria-1:bf16", _TABLE_A_HTML),
        reader_b=_StubReader("lighton-ocr-2", _TABLE_B_EXPANDED_HEADER_HTML),
    )
    assert isinstance(res, CropAgreementResult)
    assert res.agreed is True
    assert res.differences == ()
    assert res.reader_a_model == "llamaindex/ocria-1:bf16"
    assert res.reader_b_model == "lighton-ocr-2"
    assert "| PCE inflation | 1.6 | -0.1 | 2.3 | 0.4 |" in res.markdown
    # Shipped markdown preserves title/units/notes and full token multiset from reader A.
    assert "Table 1. Staff Forecast (percent change, annual rate)" in res.markdown
    assert "Note: Seasonally adjusted." in res.markdown
    # Comparison markdown strips furniture from reader B.
    assert "-11-" not in res.reader_b_markdown

    # When reader A has explicit repeated <th>2000</th> headers, verified markdown
    # returns the UN-DEDUPED converted reading preserving reader A's full numeric multiset.
    res_rev = verify_table_crop_two_readers(
        crop,
        reader_a=_StubReader("lighton-ocr-2", _TABLE_B_EXPANDED_HEADER_HTML),
        reader_b=_StubReader("llamaindex/ocria-1:bf16", _TABLE_A_HTML),
    )
    assert res_rev.agreed is True
    assert sorted(row_numbers(res_rev.markdown)) == sorted(
        row_numbers(
            "| Category | 2000 | 2000 | 2001 | 2001 |\n"
            "|  | Q3 | Q4 | Q1 | Q2 |\n"
            "| PCE inflation | 1.6 | -0.1 | 2.3 | 0.4 |\n"
            "| Core PCE | 1.2 | -0.3 | 1.9 | 0.2 |\n"
            "<page_header>-11-</page_header>"
        )
    )


@pytest.mark.parametrize(
    "mutated_b,label",
    [
        (_TABLE_B_EXPANDED_HEADER_HTML.replace("1.6", "1.8"), "digit_swap_1.6_vs_1.8"),
        (_TABLE_B_EXPANDED_HEADER_HTML.replace("-0.1", "0.1"), "sign_flip_-0.1_vs_0.1"),
        (_TABLE_B_EXPANDED_HEADER_HTML.replace("-0.1", "~0.1"), "tilde_minus_defect"),
        (
            _TABLE_B_EXPANDED_HEADER_HTML.replace(
                "<tr><td>Core PCE</td><td>1.2</td><td>-0.3</td><td>1.9</td><td>0.2</td></tr>",
                "",
            ),
            "dropped_data_row",
        ),
    ],
)
def test_two_readers_fail_closed_on_any_data_row_discrepancy(
    tmp_path: Path, mutated_b: str, label: str
) -> None:
    crop = tmp_path / f"{label}.png"
    crop.write_bytes(_TINY_PNG)

    res = verify_table_crop_two_readers(
        crop,
        reader_a=_StubReader("ocria-1", _TABLE_A_HTML),
        reader_b=_StubReader("glm-ocr", mutated_b),
    )
    assert res.agreed is False, f"{label} must fail closed"
    assert res.markdown == "", "disagreed crop must not ship verified markdown"
    assert res.differences, f"{label} must record concrete differences"


def test_two_readers_fail_closed_on_truncation_unclosed_empty_or_error(tmp_path: Path) -> None:
    crop = tmp_path / "t.png"
    crop.write_bytes(_TINY_PNG)

    # 1. Truncated reader (finish_reason="length")
    res_trunc = verify_table_crop_two_readers(
        crop,
        reader_a=_StubReader("ocria-1", _TABLE_A_HTML, finish_reason="stop"),
        reader_b=_StubReader("glm-ocr", _TABLE_B_EXPANDED_HEADER_HTML, finish_reason="length"),
    )
    assert res_trunc.agreed is False
    assert res_trunc.markdown == ""
    assert "truncated" in res_trunc.unknown_reason

    # 2. Unclosed HTML table (single reader AND both readers identically truncated)
    unclosed = "<table><tr><td>PCE</td><td>1.6</td></tr>"
    res_unclosed = verify_table_crop_two_readers(
        crop,
        reader_a=_StubReader("ocria-1", _TABLE_A_HTML),
        reader_b=_StubReader("glm-ocr", unclosed),
    )
    assert res_unclosed.agreed is False
    assert res_unclosed.markdown == ""
    assert "unclosed_markup" in res_unclosed.unknown_reason

    res_both_unclosed = verify_table_crop_two_readers(
        crop,
        reader_a=_StubReader("ocria-1", unclosed),
        reader_b=_StubReader("glm-ocr", unclosed),
    )
    assert res_both_unclosed.agreed is False
    assert res_both_unclosed.markdown == ""
    assert "both_unclosed_markup" in res_both_unclosed.unknown_reason

    # 2b. Unclosed page-furniture / watermark tag must fail closed even when table is closed.
    unclosed_furniture = "<page_header>II-14\n" + _TABLE_A_HTML
    res_unclosed_furn = verify_table_crop_two_readers(
        crop,
        reader_a=_StubReader("ocria-1", unclosed_furniture),
        reader_b=_StubReader("glm-ocr", _TABLE_B_EXPANDED_HEADER_HTML),
    )
    assert res_unclosed_furn.agreed is False
    assert res_unclosed_furn.markdown == ""
    assert "reader_a_unclosed_markup" in res_unclosed_furn.unknown_reason

    # 3. Empty output
    res_empty = verify_table_crop_two_readers(
        crop,
        reader_a=_StubReader("ocria-1", _TABLE_A_HTML),
        reader_b=_StubReader("glm-ocr", "   "),
    )
    assert res_empty.agreed is False
    assert res_empty.markdown == ""

    # 4. Reader raises exception
    res_err = verify_table_crop_two_readers(
        crop,
        reader_a=_StubReader("ocria-1", _TABLE_A_HTML),
        reader_b=_StubReader("glm-ocr", RuntimeError("connection reset")),
    )
    assert res_err.agreed is False
    assert res_err.markdown == ""
    assert "reader_b_error" in res_err.unknown_reason


# ---------------------------------------------------------------------------
# 5. Production process() wiring: OCRia two-reader crops, chart filter & gates
# ---------------------------------------------------------------------------

_PROC_TABLE_ROWS = [
    ("Total effect of decisions", ["42.8", "30.5", "2.6"]),
    ("September energy package", ["43.2", "26.8", "3.7"]),
    ("Energy price guarantee", ["24.8", "26.8", "3.7"]),
    ("Energy bill relief scheme", ["18.4", "9.1", "5.5"]),
]

_PROC_SHIFTED_MD = (
    "| Category | c1 | c2 | c3 |\n"
    "| --- | --- | --- | --- |\n"
    "| Total effect of decisions | 42.8 | 30.5 | 2.6 |\n"
    "| September energy package |  |  |  |\n"
    "| Energy price guarantee | 43.2 | 26.8 | 3.7 |\n"
    "| Energy bill relief scheme | 24.8 | 26.8 | 3.7 |\n"
)

_PROC_CLEAN_HTML_A = """\
<table>
  <tr><th>Category</th><th>c1</th><th>c2</th><th>c3</th></tr>
  <tr><td>Total effect of decisions</td><td>42.8</td><td>30.5</td><td>2.6</td></tr>
  <tr><td>September energy package</td><td>43.2</td><td>26.8</td><td>3.7</td></tr>
  <tr><td>Energy price guarantee</td><td>24.8</td><td>26.8</td><td>3.7</td></tr>
  <tr><td>Energy bill relief scheme</td><td>18.4</td><td>9.1</td><td>5.5</td></tr>
</table>"""

_PROC_CLEAN_HTML_B_AGREE = _PROC_CLEAN_HTML_A
_PROC_CLEAN_HTML_B_DISAGREE = _PROC_CLEAN_HTML_A.replace("42.8", "49.8")


def _make_born_digital_table_pdf(path: Path) -> Path:
    import fitz

    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    pg = doc.new_page()
    y = 200.0
    for label, values in _PROC_TABLE_ROWS:
        pg.insert_text((60.0, y), label, fontsize=9)
        for x, val in zip((300.0, 360.0, 420.0), values, strict=True):
            pg.insert_text((x, y), val, fontsize=9)
        y += 18.0
    pg.draw_line(fitz.Point(50, 190), fitz.Point(470, 190))
    pg.draw_line(fitz.Point(50, y), fitz.Point(470, y))
    doc.save(path)
    doc.close()
    return path


def _run_process_with_ocria_crops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    reader_b_html: str,
    strict_local: bool = False,
    native_only: bool = False,
    max_cost_zero_pinned: bool = False,
    ocria_base_url: str = "",
    ocria_second_reader_model: str = "glm-ocr",
    reader_a_exc: Exception | None = None,
) -> tuple[list[tuple[str, int]], list[tuple[str, str]], dict[int, dict], str]:
    import json

    from socr.core.config import EngineType, PipelineConfig
    from socr.core.providers import PROFILE_GEMINI, PROFILE_QWEN_LOCAL
    from socr.core.result import PageOutput, PageStatus
    from socr.pipeline.agentic import AcceptDecision
    from socr.pipeline.orchestrator import UnifiedPipeline
    from socr.tables.locate import TableBox

    pdf = _make_born_digital_table_pdf(tmp_path / "table.pdf")
    out_dir = tmp_path / "out"
    engine_calls: list[tuple[str, int]] = []
    http_calls: list[tuple[str, str]] = []

    def _fake_post(url: str, *, json: dict, timeout: float, **kw) -> _FakeResponse:
        model = str(json.get("model") or "")
        http_calls.append((url, model))
        if reader_a_exc is not None and "ocria" in model.lower():
            raise reader_a_exc
        html = _PROC_CLEAN_HTML_A if "ocria" in model.lower() else reader_b_html
        if url.endswith("/chat/completions"):
            return _FakeResponse(
                {"choices": [{"message": {"content": html}, "finish_reason": "stop"}]}
            )
        return _FakeResponse({"message": {"content": html}, "done_reason": "stop"})

    monkeypatch.setattr(httpx, "post", _fake_post)
    monkeypatch.setattr(
        "socr.tables.locate_tables",
        lambda page: [TableBox(bbox=(50.0, 185.0, 470.0, 285.0), source="ruled")],
    )

    cfg = PipelineConfig(
        agentic=True,
        quiet=True,
        primary_engine=EngineType.QWEN,
        local_engine=EngineType.QWEN,
        enabled_engines=[EngineType.QWEN, EngineType.GEMINI],
        ocria_table_crops=True,
        dual_pass_tables=True,
        auto_patch_tables=True,
        ocria_base_url=ocria_base_url,
        ocria_second_reader_model=ocria_second_reader_model,
        strict_local=strict_local,
        native_only=native_only,
        max_cost_per_page=0.0,
        max_cost_per_page_pinned=max_cost_zero_pinned,
        escalate_ambiguous_tables=True,
        table_judge_ladder=False,
        write_manifest=False,
    )
    pipe = UnifiedPipeline(cfg)
    detect = pipe.bd_detector.detect

    def _force_ocr(path: Path):
        assessment = detect(path)
        for p in assessment.pages:
            p.needs_ocr_enhancement = True
        return assessment

    pipe.bd_detector.detect = _force_ocr
    pipe._available_engines_for_agentic = lambda: (
        [PROFILE_QWEN_LOCAL] if strict_local else [PROFILE_QWEN_LOCAL, PROFILE_GEMINI]
    )
    pipe._resolve_judge_model = lambda *a, **k: ""
    pipe._resolve_crop_vlm_model = lambda: None

    def _fake_run(state, page_nums, native_pages, engine_type, phase, profile=None, **kw):
        out = []
        for pn in page_nums:
            engine_calls.append((engine_type.value, pn))
            out.append(
                PageOutput(
                    page_num=pn,
                    text=_PROC_SHIFTED_MD,
                    status=PageStatus.SUCCESS,
                    engine=engine_type.value,
                )
            )
        return out

    pipe._run_engine_on_pages = _fake_run

    class _AcceptAllJudge:
        def assess(self, output: PageOutput, provider) -> AcceptDecision:
            return AcceptDecision(accept=True, reason="faithful")

    pipe._build_page_judge = lambda state: _AcceptAllJudge()
    pipe.process(pdf, output_dir=out_dir)

    sidecars = {int(p.stem): json.loads(p.read_text()) for p in out_dir.rglob("pages/*.json")}
    md_files = list(out_dir.rglob("pages/00001.md"))
    md_text = md_files[0].read_text() if md_files else ""
    return engine_calls, http_calls, sidecars, md_text


def test_process_ocria_two_reader_crop_agree_saves_paid_gemini_and_disagree_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real ``process()`` paired difference (identical page, changing only reader B's cell):

    * Agree arm: OCRia-1 + GLM-OCR agree on the clean crop -> patches page text ->
      re-judge accepts -> GH-96 sees 100% exactness and skips paid Gemini ($0 cost).
    * Disagree arm: GLM-OCR swaps 42.8 -> 49.8 -> ``TwoReaderCropTableReader`` fails
      closed -> emits ``dualpass_crop_failed`` (``two_reader_disagree``), leaves page
      unpatched, and GH-96 still escalates to Gemini.
    """
    agree_calls, agree_http, agree_sc, agree_md = _run_process_with_ocria_crops(
        tmp_path / "agree", monkeypatch, reader_b_html=_PROC_CLEAN_HTML_B_AGREE
    )
    disagree_calls, disagree_http, disagree_sc, disagree_md = _run_process_with_ocria_crops(
        tmp_path / "disagree", monkeypatch, reader_b_html=_PROC_CLEAN_HTML_B_DISAGREE
    )

    assert len(agree_http) == 2 and any("ocria" in m for _u, m in agree_http)
    assert [c for c in agree_calls if c[0] == "gemini"] == [], (
        f"agreed OCRia crop should eliminate paid Gemini call: {agree_calls}"
    )
    assert agree_sc[1]["page_cost_usd"] == 0.0
    assert "18.4" in agree_md and "5.5" in agree_md

    assert len(disagree_http) == 2
    assert len([c for c in disagree_calls if c[0] == "gemini"]) == 1, (
        f"disagreed crop must not patch away GH-96 escalation: {disagree_calls}"
    )
    fail_events = [
        e for e in disagree_sc[1].get("audit_events", []) if e.get("kind") == "dualpass_crop_failed"
    ]
    assert fail_events, "disagreed crop must emit dualpass_crop_failed distrust event"
    assert "two_reader_disagree" in str(fail_events[0].get("data") or "")
    assert "49.8" not in disagree_md


def test_two_reader_timeout_propagates_emits_crop_timeout_and_trips_cascade_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When reader A hits ``TotalDeadlineExceeded``, ``verify_table_crop_two_readers``
    must propagate the timeout (NOT call reader B), and ``TableCropExtractor`` must
    record ``dualpass_crop_timeout`` and trip ``_backend_degraded`` on remaining boxes."""
    import json

    from socr.core.ollama_utils import TotalDeadlineExceeded
    from socr.tables.extract import TableCropExtractor
    from socr.tables.locate import TableBox

    pdf = _make_born_digital_table_pdf(tmp_path / "timeout.pdf")
    calls_a = 0
    calls_b = 0

    class _TimeoutReaderA:
        model = DEFAULT_OCRIA_MODEL
        backend = "ollama"

        def read_image(self, image: Path | str | bytes) -> tuple[str, str | None]:
            nonlocal calls_a
            calls_a += 1
            raise TotalDeadlineExceeded("reader A wedged past deadline")

    class _CountingReaderB:
        model = "glm-ocr"
        backend = "ollama"

        def read_image(self, image: Path | str | bytes) -> tuple[str, str | None]:
            nonlocal calls_b
            calls_b += 1
            return _PROC_CLEAN_HTML_B_AGREE, "stop"

    monkeypatch.setattr("socr.tables.extract._probe_reader_idle", lambda reader: False)
    extractor = TableCropExtractor(
        TwoReaderCropTableReader(_TimeoutReaderA(), _CountingReaderB(), timeout=10.0)
    )
    boxes = [
        TableBox(bbox=(50.0, 185.0, 470.0, 235.0), source="ruled"),
        TableBox(bbox=(50.0, 240.0, 470.0, 285.0), source="ruled"),
    ]
    crops = extractor.extract(pdf, 1, boxes, cascade_probe=True)

    assert len(crops) == 2
    assert getattr(crops[0], "_timed_out", False) is True
    assert getattr(crops[1], "_failed", "") == "backend_degraded"
    assert getattr(extractor, "_backend_degraded", False) is True
    assert calls_a == 1, "cascade guard must stop reader A on subsequent boxes"
    assert calls_b == 0, "reader B must NOT run after reader A times out"

    # End-to-end through real process(): surfaces dualpass_crop_timeout in sidecar + tables_trust.
    _calls, proc_http, sc, _md = _run_process_with_ocria_crops(
        tmp_path / "proc_timeout",
        monkeypatch,
        reader_b_html=_PROC_CLEAN_HTML_B_AGREE,
        reader_a_exc=TotalDeadlineExceeded("reader A timed out"),
    )
    assert len(proc_http) == 1, f"reader B must not run after reader A timeout: {proc_http}"
    kinds = [e.get("kind") for e in sc[1].get("audit_events", [])]
    assert "dualpass_crop_timeout" in kinds
    trust_files = list((tmp_path / "proc_timeout" / "out").rglob("tables_trust.json"))
    assert trust_files
    p1_trust = (json.loads(trust_files[0].read_text()).get("pages") or {}).get("1") or {}
    assert "dualpass_crop_timeout" in (p1_trust.get("reasons") or [])


def test_normalize_and_verify_fail_closed_on_extra_uncompared_pipe_table(tmp_path: Path) -> None:
    """A stray Markdown pipe table alongside an HTML ``<table>`` must be compared
    (never silently shipped unverified), and any table hidden inside a furniture tag
    must fail closed as ``uncompared_table_content``."""
    crop = tmp_path / "mixed.png"
    crop.write_bytes(_TINY_PNG)

    extra_pipe_table = "\n\n| Extra | Val |\n| --- | --- |\n| Bonus | 99.9 |\n"
    raw_a_mixed = _TABLE_A_HTML + extra_pipe_table

    norm_mixed = normalize_html_table_for_comparison(raw_a_mixed)
    assert "99.9" in norm_mixed

    res_mixed = verify_table_crop_two_readers(
        crop,
        reader_a=_StubReader("ocria-1", raw_a_mixed),
        reader_b=_StubReader("glm-ocr", _TABLE_B_EXPANDED_HEADER_HTML),
    )
    assert res_mixed.agreed is False
    assert res_mixed.markdown == ""

    # Belt-and-suspenders: a pipe table tucked inside <page_header> would be stripped
    # during comparison but kept in _converted_reading_markdown -> must fail closed.
    raw_a_furniture_table = f"<page_header>{extra_pipe_table}</page_header>\n{_TABLE_A_HTML}"
    res_furn = verify_table_crop_two_readers(
        crop,
        reader_a=_StubReader("ocria-1", raw_a_furniture_table),
        reader_b=_StubReader("glm-ocr", _TABLE_B_EXPANDED_HEADER_HTML),
    )
    assert res_furn.agreed is False
    assert res_furn.markdown == ""
    assert res_furn.unknown_reason == "uncompared_table_content"


def test_process_ocria_crops_respects_native_only_and_strict_local_remote_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Policy gates:
    * ``--native-only`` must never construct OCRia extractor or ``OCRiaEngine``
      (load-bearing against both ``_build_ocria_crop_extractor`` and the loop guard).
    * ``--strict-local`` ignores ambient ``OCRIA_BASE_URL`` and runs locally on Ollama,
      permits explicit loopback vLLM URLs (``127.0.0.1`` / ``localhost``), and refuses
      explicit non-loopback URLs or ``:cloud`` models with ``ocria_crop_remote_refused``.
    """
    import json

    from socr.core.config import PipelineConfig
    from socr.core.document import DocumentHandle
    from socr.core.state import DocumentState
    from socr.pipeline.orchestrator import UnifiedPipeline

    # 1. --native-only: load-bearing check on _build_ocria_crop_extractor + constructor spy.
    pipe_native = UnifiedPipeline(
        PipelineConfig(ocria_table_crops=True, dual_pass_tables=True, native_only=True)
    )
    assert (
        pipe_native._build_ocria_crop_extractor(DocumentState(DocumentHandle(Path("dummy.pdf"))))
        is None
    )
    constructed: list[str] = []
    real_init = OCRiaEngine.__init__

    def _spy_init(self, *args, **kwargs):
        constructed.append("ocria")
        return real_init(self, *args, **kwargs)

    monkeypatch.setattr(OCRiaEngine, "__init__", _spy_init)
    _c1, http_native, _sc1, _md1 = _run_process_with_ocria_crops(
        tmp_path / "native_only",
        monkeypatch,
        reader_b_html=_PROC_CLEAN_HTML_B_AGREE,
        native_only=True,
    )
    assert http_native == []
    assert constructed == []
    monkeypatch.setattr(OCRiaEngine, "__init__", real_init)

    # 2. --strict-local with ambient OCRIA_BASE_URL: ignores ambient env and reads locally!
    monkeypatch.setenv(OCRIA_BASE_URL_ENV, "http://remote-h200.internal:8000/v1")
    _c2, http_ambient, _sc2, _md2 = _run_process_with_ocria_crops(
        tmp_path / "strict_ambient_env",
        monkeypatch,
        reader_b_html=_PROC_CLEAN_HTML_B_AGREE,
        strict_local=True,
    )
    assert len(http_ambient) == 2
    assert all("remote-h200.internal" not in url for url, _m in http_ambient)
    assert all("/api/chat" in url for url, _m in http_ambient)
    monkeypatch.delenv(OCRIA_BASE_URL_ENV, raising=False)

    # 3. --strict-local with explicit loopback vLLM URL: permitted (local server / SSH tunnel).
    _c3, http_loopback, _sc3, _md3 = _run_process_with_ocria_crops(
        tmp_path / "strict_loopback_vllm",
        monkeypatch,
        reader_b_html=_PROC_CLEAN_HTML_B_AGREE,
        strict_local=True,
        ocria_base_url="http://127.0.0.1:8000/v1",
    )
    assert len(http_loopback) == 2
    assert any(url == "http://127.0.0.1:8000/v1/chat/completions" for url, _m in http_loopback)

    # 4. --strict-local with explicit non-loopback URL: refused, zero HTTP calls.
    _c4, http_remote, _sc4, _md4 = _run_process_with_ocria_crops(
        tmp_path / "strict_remote_explicit",
        monkeypatch,
        reader_b_html=_PROC_CLEAN_HTML_B_AGREE,
        strict_local=True,
        ocria_base_url="http://remote-h200.internal:8000/v1",
    )
    assert http_remote == []
    audit_files_4 = list((tmp_path / "strict_remote_explicit" / "out").rglob("audit_log.json"))
    assert audit_files_4
    events_4 = json.loads(audit_files_4[0].read_text()).get("events") or []
    assert any(e.get("kind") == "ocria_crop_remote_refused" for e in events_4)

    # 5. Pinned --max-cost-per-page 0 with :cloud second reader: refused, zero HTTP calls.
    _c5, http_zero, _sc5, _md5 = _run_process_with_ocria_crops(
        tmp_path / "zero_cap_cloud",
        monkeypatch,
        reader_b_html=_PROC_CLEAN_HTML_B_AGREE,
        max_cost_zero_pinned=True,
        ocria_second_reader_model="glm-5:cloud",
    )
    assert http_zero == []
    audit_files_5 = list((tmp_path / "zero_cap_cloud" / "out").rglob("audit_log.json"))
    assert audit_files_5
    events_5 = json.loads(audit_files_5[0].read_text()).get("events") or []
    assert any(e.get("kind") == "ocria_crop_remote_refused" for e in events_5)


def test_cli_ocria_table_crops_flag_wires_into_build_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``socr process --ocria-table-crops`` must reach ``PipelineConfig`` and imply dual-pass."""
    from click.testing import CliRunner

    import socr.cli as cli_mod

    seen: dict = {}

    class _Stop(Exception):
        pass

    real_build = cli_mod.build_config

    def _spy(**kwargs):
        seen["cfg"] = real_build(**kwargs)
        raise _Stop

    monkeypatch.setattr(cli_mod, "build_config", _spy)
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    res = CliRunner().invoke(
        cli_mod.cli,
        [
            "process",
            str(pdf),
            "--ocria-table-crops",
            "--ocria-model",
            "llamaindex/ocria-1:bf16",
            "--ocria-second-reader-model",
            "lighton-ocr-2",
        ],
    )
    assert isinstance(res.exception, _Stop)
    cfg = seen["cfg"]
    assert cfg.ocria_table_crops is True
    assert cfg.dual_pass_tables is True
    assert cfg.ocria_model == "llamaindex/ocria-1:bf16"
    assert cfg.ocria_second_reader_model == "lighton-ocr-2"

    # Contradictory --ocria-table-crops + --no-dual-pass-tables must fail loudly.
    bad = CliRunner().invoke(
        cli_mod.cli,
        ["process", str(pdf), "--ocria-table-crops", "--no-dual-pass-tables"],
    )
    assert bad.exit_code != 0
    assert "cannot be combined" in bad.output

    # Passing --ocria-model without --ocria-table-crops warns instead of silently ignoring.
    warn = CliRunner().invoke(
        cli_mod.cli,
        ["process", str(pdf), "--ocria-model", "custom/ocria"],
    )
    assert isinstance(warn.exception, _Stop)
    assert "ignored without --ocria-table-crops" in warn.output


def test_ocria_allow_env_base_url_kwarg_and_second_reader_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``OCRiaEngine(allow_env_base_url=False)`` ignores ambient ``OCRIA_BASE_URL``,
    and reader B reads ``OCRIA_SECOND_READER_API_KEY`` rather than ``OCRIA_API_KEY``."""
    from socr.core.config import PipelineConfig
    from socr.core.document import DocumentHandle
    from socr.core.state import DocumentState
    from socr.pipeline.orchestrator import UnifiedPipeline

    monkeypatch.setenv(OCRIA_BASE_URL_ENV, "http://ambient:8000/v1")
    monkeypatch.setenv(OCRIA_API_KEY_ENV, "reader-a-secret")
    monkeypatch.setenv(OCRIA_SECOND_READER_API_KEY_ENV, "reader-b-secret")

    local_only = OCRiaEngine(allow_env_base_url=False)
    assert local_only.backend == "ollama"
    assert local_only.config.base_url == ""

    pipe = UnifiedPipeline(
        PipelineConfig(
            ocria_table_crops=True,
            dual_pass_tables=True,
            ocria_base_url="http://node-a:8000/v1",
            ocria_second_reader_base_url="http://node-b:8001/v1",
        )
    )
    ext = pipe._build_ocria_crop_extractor(DocumentState(DocumentHandle(Path("dummy.pdf"))))
    assert ext is not None
    assert ext._reader.reader_a.config.api_key == "reader-a-secret"
    assert ext._reader.reader_b.config.api_key == "reader-b-secret"

    # Without OCRIA_SECOND_READER_API_KEY set, reader A's key must NOT leak to reader B.
    monkeypatch.delenv(OCRIA_SECOND_READER_API_KEY_ENV, raising=False)
    ext2 = pipe._build_ocria_crop_extractor(DocumentState(DocumentHandle(Path("dummy.pdf"))))
    assert ext2 is not None
    assert ext2._reader.reader_a.config.api_key == "reader-a-secret"
    assert ext2._reader.reader_b.config.api_key == ""


def test_two_reader_adapter_exposes_real_model_backend_and_probes_both_canaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Idle canary sees real model/backend and dispatches vLLM vs Ollama for both readers."""
    from socr.core.config import PipelineConfig
    from socr.core.document import DocumentHandle
    from socr.core.state import DocumentState
    from socr.pipeline.orchestrator import UnifiedPipeline
    from socr.tables import extract as extract_mod

    pipe = UnifiedPipeline(
        PipelineConfig(
            ocria_table_crops=True,
            dual_pass_tables=True,
            ocria_base_url="http://127.0.0.1:8000/v1",
        )
    )
    ext = pipe._build_ocria_crop_extractor(DocumentState(DocumentHandle(Path("dummy.pdf"))))
    assert ext is not None
    assert ext._reader.model == DEFAULT_OCRIA_MODEL
    assert ext._reader.backend == "vllm"
    assert "+" not in ext._reader.model
    assert ext._reader.timeout == pytest.approx(600.0)

    openai_probes: list[tuple[str, str | None]] = []
    ollama_probes: list[tuple[str, str | None]] = []

    def _fake_openai_probe(host: str, *, model: str | None = None) -> bool:
        openai_probes.append((host, model))
        return True

    def _fake_ollama_probe(host: str, *, model: str | None = None) -> bool:
        ollama_probes.append((host, model))
        return False

    monkeypatch.setattr(extract_mod, "probe_openai_server_idle", _fake_openai_probe)
    monkeypatch.setattr(extract_mod, "probe_ollama_idle", _fake_ollama_probe)

    assert extract_mod._probe_reader_idle(ext._reader) is False
    assert openai_probes == [("http://127.0.0.1:8000/v1", DEFAULT_OCRIA_MODEL)]
    assert len(ollama_probes) == 1 and ollama_probes[0][1] == "glm-ocr"
