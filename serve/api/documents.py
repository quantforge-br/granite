"""Documents in message content: Anthropic `document` blocks, Chat Completions `file` parts and Responses `input_file`
parts become the text and image items every API's content is made of. A PDF gives its text layer page by page; a page
with little or no text gives its main embedded image (a scan, a slide's picture) to the vision encoder too. Plain-text documents
give their text. Reading the same bytes again is a cache hit, so a document resent on every turn of a conversation
renders the same prompt and costs no second parse."""
from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import io
import logging
import posixpath
import re
import threading
import time
import urllib.parse
import zipfile
from collections import OrderedDict
from xml.etree import ElementTree

from serve.engine.image_source import BASE64_SPACE, IMAGE_MAX_PIXELS, ImageRefused, ImageSources, load_image

DOCUMENT_PARTS = ("document", "file", "input_file", "search_result")
MAX_DOCUMENT_BYTES = 64 << 20       # one document's bytes after base64
MAX_PAGES = 600                     # pages read from one PDF
MIN_SCAN_PIXELS = 64 * 64           # a smaller image on a page without text is decoration, not the page
SPARSE_TEXT = 200                   # a page with less text is read with its main image too (a stamped scan, a slide)
MIN_PICTURE_PIXELS = 512 * 512      # the main image of a page that has some text must be this large
MAX_IMAGE_BYTES = 512 << 20         # the page images of one PDF, as sent on
# what pypdf may unpack for one page image: IMAGE_MAX_PIXELS of up to four bytes, and as much again on the way there
_IMAGE_LIMITS = {**dict.fromkeys(("image_maximum_buffer_size", "zlib_maximum_output_length", "lzw_maximum_output_length",
                                  "run_length_maximum_output_length", "jbig2_maximum_output_length"), 4 * IMAGE_MAX_PIXELS),
                 "stream_decoding_work_maximum_length": 8 * IMAGE_MAX_PIXELS}
_CACHE_ENTRIES = 32
_CACHE_BYTES = 256 << 20            # what the cached PDFs' items hold together

_cache: OrderedDict[str, tuple] = OrderedDict()     # key -> (what _read_pdf returned, its items' size)
_cache_lock = threading.Lock()
_request = threading.local()                # the image-source policy of the request this thread serves
_parses = threading.Semaphore(2)            # files are parsed outside the request turn: this bounds the CPU and memory
_OFFICE_TYPES = {"application/vnd.openxmlformats-officedocument.wordprocessingml.document": "Word (.docx)",
                 "application/vnd.openxmlformats-officedocument.presentationml.presentation": "PowerPoint (.pptx)",
                 "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "Excel (.xlsx)"}
MAX_PART_BYTES = 64 << 20           # one XML part of an Office file, unpacked
MAX_PARTS_BYTES = 256 << 20         # all the parts read from one Office file, unpacked
MAX_SHEETS_TEXT = 64_000_000        # characters of one Excel file's sheets: many cells may name one shared text
_TEXT_TYPES = ("application/json", "application/xml", "application/x-yaml", "application/yaml", "application/csv",
               "application/javascript", "application/x-sh")


def is_document(part) -> bool:
    return isinstance(part, dict) and part.get("type") in DOCUMENT_PARTS


def has_document(content) -> bool:
    return isinstance(content, list) and any(is_document(p) for p in content)


def expand_documents(content: list) -> list:
    """`content` with each document part replaced by its text and image items, in place. A document beside other
    parts is set off from them by blank lines, so a tool result's caption and the document text stay apart."""
    out = []
    for k, part in enumerate(content):
        if not is_document(part):
            out.append(part)
            continue
        items = [dict(i) for i in _document_items(part)]
        if items and items[0]["type"] == "text" and k > 0:
            items[0]["text"] = "\n\n" + items[0]["text"]
        if items and items[-1]["type"] == "text" and k < len(content) - 1:
            items[-1]["text"] += "\n\n"
        out.extend(items)
    return out


@contextlib.contextmanager
def sources(allowed: ImageSources):
    """While a request is turned into messages: a document named by URL or path is read under `allowed`, the policy
    its images get. Outside one, every such document is refused."""
    _request.allowed = allowed
    try:
        yield
    finally:
        _request.allowed = None


def _fetch(source: str, name: str) -> bytes:
    try:
        return load_image(source, getattr(_request, "allowed", None) or ImageSources())
    except ImageRefused as e:
        print(f"[server] error: document {_quoted(name)}: {e.log_line}", flush=True)
        raise ValueError(f"document {name!r}: {e}") from None
    except ValueError as e:
        raise ValueError(f"document {name!r}: {e}") from None


def _given(value) -> str:
    return value if isinstance(value, str) else ""


def _url_name(source: str) -> str:
    """The file name a URL or a path ends in (either separator)."""
    path = source
    if re.match(r"[a-zA-Z][a-zA-Z0-9+.-]+://", source):
        try:
            path = urllib.parse.unquote(urllib.parse.urlsplit(source).path)
        except ValueError:
            path = ""
    return re.split(r"[\\/]", path.rstrip("\\/"))[-1] or "document"


# ------------------------------------------------------------------------------------------------ the part shapes
def _document_items(part: dict) -> tuple:
    kind = part["type"]
    if kind == "document":                                   # Anthropic Messages
        return _anthropic(part)
    if kind == "search_result":                              # Anthropic Messages: a passage with its title and source
        return (_text_item(_search_result(part)),)
    spec = part.get("file") if kind == "file" else part      # Chat Completions nests the fields under "file"
    if not isinstance(spec, dict):
        raise ValueError(f"a {kind} part needs a \"file\" object with file_data")
    name = _given(spec.get("filename")) or "document"
    if spec.get("file_data"):
        media, data = _data_url(spec["file_data"], kind)
        return _read(data, media, name, None, spec.get("pages"))
    if spec.get("file_id"):
        raise ValueError(f"{kind}: this server keeps no files, so a file_id cannot be read; send the file's bytes "
                         "as file_data (a data: URL)")
    if isinstance(spec.get("file_url"), str) and spec["file_url"]:
        name = _given(spec.get("filename")) or _url_name(spec["file_url"])
        return _read(_fetch(spec["file_url"], name), "", name, None, spec.get("pages"))
    raise ValueError(f"a {kind} part needs file_data (a data: URL with the file's bytes) or file_url")


def _anthropic(part: dict) -> tuple:
    src = part.get("source")
    if not isinstance(src, dict):
        raise ValueError("a document block needs a source object")
    name = _given(part.get("title")) or "document"
    context = part.get("context") if isinstance(part.get("context"), str) else None
    kind = src.get("type")
    if kind == "base64":
        return _read(_b64(src.get("data"), "document source.data"), _given(src.get("media_type")), name, context,
                     part.get("pages"))
    if kind == "text":
        if not isinstance(src.get("data"), str):
            raise ValueError("a text document's source.data must be a string")
        return (_text_item(_wrap(name, None, context, _clean(src["data"]))),)
    if kind == "content":                                   # the client's own text and image blocks
        body = src.get("content")
        if isinstance(body, str):
            return (_text_item(_wrap(name, None, context, body)),)
        if not isinstance(body, list):
            raise ValueError("a content document's source.content must be a string or a list of blocks")
        items = [_text_item(_header(name, None, context))]
        for block in body:
            if isinstance(block, dict) and block.get("type") == "text":
                items.append(_text_item(block.get("text") or ""))
            elif isinstance(block, dict) and block.get("type") == "image":
                items.append(block)
            else:
                raise ValueError("a content document holds text and image blocks only")
        items.append(_text_item(_FOOTER))
        return tuple(items)
    if kind == "file":
        raise ValueError("document: this server keeps no files, so a file_id cannot be read; send the file's bytes "
                         "as a base64 source")
    if kind == "url":
        if not isinstance(src.get("url"), str) or not src["url"]:
            raise ValueError("a url document needs source.url")
        name = _given(part.get("title")) or _url_name(src["url"])
        return _read(_fetch(src["url"], name), "", name, context, part.get("pages"))
    raise ValueError(f"document source type {kind!r} is not supported (base64, text and content are)")


def _data_url(value, kind: str) -> tuple[str, bytes]:
    """file_data as (media type, bytes): a data: URL, or bare base64 as some clients send it."""
    if not isinstance(value, str):
        raise ValueError(f"{kind}: file_data must be a string")
    head, comma, body = value.partition(",")
    if head[:5].lower() != "data:" or not comma:
        return "", _b64(value, f"{kind} file_data")
    media, *params = head[5:].split(";")
    if "base64" in (p.strip().lower() for p in params):
        return media, _b64(body, f"{kind} file_data")
    data = urllib.parse.unquote_to_bytes(body)
    if len(data) > MAX_DOCUMENT_BYTES:
        raise ValueError(f"{kind} file_data: a document is limited to {MAX_DOCUMENT_BYTES >> 20} MiB")
    return media, data


def _b64(value, what: str) -> bytes:
    if not isinstance(value, str):
        raise ValueError(f"{what} must be a base64 string")
    value = value.translate(BASE64_SPACE)
    if len(value) > MAX_DOCUMENT_BYTES * 4 // 3 + 4:
        raise ValueError(f"{what}: a document is limited to {MAX_DOCUMENT_BYTES >> 20} MiB")
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError(f"{what} is not valid base64") from None


# ------------------------------------------------------------------------------------------------ reading
def _read(data: bytes, media: str, name: str, context: str | None, want=None) -> tuple:
    """A document's items; `want` (a granite extension: "1-5,8") names the PDF pages to read, None all of them."""
    media = media.split(";")[0].strip().lower()
    pdf = data[:1024].lstrip().startswith(b"%PDF-")
    if media == "application/pdf" or (pdf and media in ("", "application/octet-stream")):
        if not pdf:
            raise ValueError(f"document {name!r} is not a PDF (it does not start with %PDF-)")
        key = f"pdf:{hashlib.sha256(data).hexdigest()}:{want!r}"
        with _cache_lock:
            hit = _cache.get(key)
            if hit is not None:
                _cache.move_to_end(key)
        if hit is None:
            with _parses:
                found = _read_pdf(data, name, want)
            hit = found, sum(len(i.get("text") or i.get("image_url") or "") for i in found[2])
            with _cache_lock:
                _cache[key] = hit
                while len(_cache) > _CACHE_ENTRIES or sum(size for _, size in _cache.values()) > _CACHE_BYTES:
                    _cache.popitem(last=False)
        pages, read, items = hit[0]
        return _framed(name, pages, read, context, items)
    if want is not None:
        raise ValueError(f"document {name!r}: pages are named in PDF documents only")
    office = _office_kind(data) if media in _OFFICE_TYPES or media in ("", "application/octet-stream") else None
    if office:
        with _parses:
            body, count = _read_office(data, name, office)
        return (_text_item(_wrap(name, None, context, body, count)),)
    if media in _OFFICE_TYPES:
        raise ValueError(f"document {name!r} is not a {_OFFICE_TYPES[media]} file")
    if media.startswith("text/") or media in _TEXT_TYPES or (media in ("", "application/octet-stream") and not pdf):
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError(f"document {name!r} is not UTF-8 text") from None
        return (_text_item(_wrap(name, None, context, _clean(text))),)
    raise ValueError(f"document {name!r}: media type {media!r} is not read (PDF, Word, PowerPoint, Excel and text "
                     "documents are)")


def _read_pdf(data: bytes, name: str, want) -> tuple[int, str | None, tuple]:
    """(pages, the pages read as named or None for all, items) for a PDF: a text item per run of text pages and an
    image item per page read as its image. Items carry page text only; _framed adds the frame."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ValueError("this server cannot read PDF documents: pypdf is missing (pip install -r requirements.txt)") \
            from None
    logging.getLogger("pypdf").setLevel(logging.ERROR)     # damaged-but-readable files warn on every object
    t0 = time.monotonic()
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError(f"document {name!r} is a password-protected PDF")
        n = len(reader.pages)
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001  pypdf raises many kinds on a damaged file
        raise ValueError(f"document {name!r} could not be read as a PDF: {e}") from None
    chosen, read = _page_list(want, n, name)
    items, text, scans, chars, image_bytes = [], [], 0, 0, 0
    for k in chosen:
        try:
            page = reader.pages[k]
            body = _clean(page.extract_text() or "")
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"document {name!r}: page {k + 1} could not be read: {e}") from None
        chars += len(body)
        try:
            image = None if len(body) >= SPARSE_TEXT else _scan_of(page, MIN_PICTURE_PIXELS if body else MIN_SCAN_PIXELS)
        except ValueError as e:
            raise ValueError(f"document {name!r}: page {k + 1}: {e}") from None
        if image is None:
            text.append(f"[page {k + 1}]\n{body}\n" if body else f"[page {k + 1}: no text]\n")
            continue
        scans += 1
        image_bytes += len(image)
        if image_bytes > MAX_IMAGE_BYTES:
            raise ValueError(f"document {name!r}: its page images are larger than {MAX_IMAGE_BYTES >> 20} MiB "
                             "(name the pages to read with \"pages\")")
        text.append(f"[page {k + 1}, with its image]\n{body}\n" if body else f"[page {k + 1}: scanned, as an image]\n")
        items.append(_text_item("\n".join(text)))
        items.append({"type": "image_url", "image_url": image})
        text = []
    if text:
        items.append(_text_item("\n".join(text)))
    print(f"[server] document: {_quoted(name)} {n} pages" + (f", read {read}" if read else "") +
          f", {scans} as images, {chars} chars of text, {time.monotonic() - t0:.2f}s", flush=True)
    return n, read, tuple(items)


def _page_list(want, n: int, name: str) -> tuple[list[int], str | None]:
    """The 0-based pages `want` names ("3", "1-5", "1-5,8", or a number), in order without repeats, and the 1-based
    ranges as text; None names every page. ValueError for more than MAX_PAGES, before they are listed."""
    def at_most(count: int) -> None:
        if count > MAX_PAGES:
            raise ValueError(f"document {name!r}: {count} pages; at most {MAX_PAGES} are read per document "
                             "(name the ones to read with \"pages\")")
    if want is None:
        at_most(n)
        return list(range(n)), None
    if isinstance(want, int) and not isinstance(want, bool):
        want = str(want)
    usage = f"document {name!r}: pages must name pages and ranges such as \"1-5,8\", not {want!r}"
    if not isinstance(want, str) or not want.strip():
        raise ValueError(usage)
    spans = []
    for piece in want.split(","):
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", piece)
        if not m:
            raise ValueError(usage)
        first, last = int(m.group(1)), int(m.group(2) or m.group(1))
        if first < 1 or last < first:
            raise ValueError(usage)
        if last > n:
            raise ValueError(f"document {name!r}: page {last} is past its end ({n} pages)")
        spans.append((first, last))
    runs = []
    for first, last in sorted(spans):
        if runs and first <= runs[-1][1] + 1:
            runs[-1][1] = max(runs[-1][1], last)
        else:
            runs.append([first, last])
    at_most(sum(last - first + 1 for first, last in runs))
    return ([k for first, last in runs for k in range(first - 1, last)],
            ",".join(f"{first}" if first == last else f"{first}-{last}" for first, last in runs))


def _stated_pixels(page, name) -> int:
    """The size the page's image `name` states, read without decoding it; 0 when it states none. A name is a list for
    an image inside a form."""
    try:
        if name[0] == "~":                            # an inline image, decoded with the page
            return page.images[name].image.width * page.images[name].image.height
        node = page
        for part in [name] if isinstance(name, str) else name:
            node = node["/Resources"]["/XObject"][part]
        return int(node["/Width"]) * int(node["/Height"])
    except Exception:  # noqa: BLE001  a damaged image
        return 0


def _scan_of(page, min_pixels: int) -> str | None:
    """The largest embedded image of a page that can be decoded, as a data: URL, or None when it has fewer than
    `min_pixels`. ValueError for one past the encoder's IMAGE_MAX_PIXELS, before it is decoded."""
    from pypdf import apply_configuration
    from pypdf.errors import LimitReachedError
    try:
        sizes = [(_stated_pixels(page, name), name) for name in page.images.keys()]
    except Exception:  # noqa: BLE001  damaged resources
        return None
    for pixels, name in sorted(sizes, key=lambda s: s[0], reverse=True):
        if pixels > IMAGE_MAX_PIXELS:
            raise ValueError(f"its image is larger than {IMAGE_MAX_PIXELS >> 20} megapixels")
        if pixels < min_pixels:
            return None
        try:
            with apply_configuration(**_IMAGE_LIMITS):
                img = page.images[name]
                pil = img.image
        except LimitReachedError as e:
            raise ValueError(f"its image is too large to read: {e}") from None
        except Exception:  # noqa: BLE001  an image filter pypdf cannot decode
            continue
        if pil is not None:
            break
    else:
        return None
    if (pil.format or "").upper() == "JPEG" and img.data[:2] == b"\xff\xd8":
        raw, media = img.data, "image/jpeg"           # the scan's own bytes, not a second encoding
    else:
        out = io.BytesIO()
        if pil.mode not in ("RGB", "L", "RGBA", "LA"):
            pil = pil.convert("RGB")
        pil.save(out, format="PNG", compress_level=1)     # read once on this machine: a large scan takes seconds at 6
        raw, media = out.getvalue(), "image/png"
    return f"data:{media};base64,{base64.b64encode(raw).decode()}"


# ------------------------------------------------------------------------------------------------ Office files
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PR = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"


def _office_kind(data: bytes) -> str | None:
    if not data.startswith(b"PK\x03\x04"):
        return None
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = set(z.namelist())
    except (zipfile.BadZipFile, ValueError):
        return None
    for part, kind in (("word/document.xml", "docx"), ("ppt/presentation.xml", "pptx"), ("xl/workbook.xml", "xlsx")):
        if part in names:
            return kind
    return None


def _read_office(data: bytes, name: str, kind: str) -> tuple[str, str]:
    """(text, the frame's count attribute) of a Word, PowerPoint or Excel file."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            left = [MAX_PARTS_BYTES]
            part = lambda path: _xml(z, path, left)   # noqa: E731
            if kind == "docx":
                return _docx(part("word/document.xml")), ""
            if kind == "pptx":
                slides = _targets(part, "ppt/presentation.xml", "ppt/_rels/presentation.xml.rels", "ppt/",
                                  f"{_PR}Relationship", "sldIdLst")
                body = "\n\n".join(f"[slide {k}]\n" + _paragraphs(part(path), f"{_A}p", f"{_A}t")
                                    for k, (_, path) in enumerate(slides, 1))
                return body, f'slides="{len(slides)}"'
            sheets = _targets(part, "xl/workbook.xml", "xl/_rels/workbook.xml.rels", "xl/", f"{_PR}Relationship",
                              "sheets")
            shared = [_string(si) for si in part("xl/sharedStrings.xml").iterfind(f"{_S}si")] \
                if "xl/sharedStrings.xml" in z.namelist() else []
            room = [MAX_SHEETS_TEXT]
            body = "\n\n".join(f"[sheet {title}]\n" + _sheet(part(path), shared, room) for title, path in sheets)
            return body, f'sheets="{len(sheets)}"'
    except ValueError as e:
        raise ValueError(f"document {name!r}: {e}") from None
    except Exception as e:  # noqa: BLE001  a damaged archive or XML part
        raise ValueError(f"document {name!r} could not be read as a {kind} file: {e}") from None


def _xml(z: zipfile.ZipFile, path: str, left: list[int]):
    """The parsed part `path`; `left`: the bytes the file's parts may still unpack to."""
    info = z.getinfo(path)
    if info.file_size > MAX_PART_BYTES:
        raise ValueError(f"an Office part is larger than {MAX_PART_BYTES >> 20} MiB unpacked")
    with z.open(info) as f:
        raw = f.read(min(MAX_PART_BYTES, left[0]) + 1)
    if len(raw) > MAX_PART_BYTES:
        raise ValueError(f"an Office part is larger than {MAX_PART_BYTES >> 20} MiB unpacked")
    if len(raw) > left[0]:
        raise ValueError(f"an Office file's parts are larger than {MAX_PARTS_BYTES >> 20} MiB unpacked")
    left[0] -= len(raw)
    return ElementTree.fromstring(raw)


def _targets(part, main: str, rels: str, base: str, rel_tag: str, list_tag: str) -> list[tuple[str, str]]:
    """(name, part path) of the slides or sheets `main` lists, in its order, through its relationships."""
    links = {r.get("Id"): r.get("Target", "") for r in part(rels).iter(rel_tag) if r.get("TargetMode") != "External"}
    out = []
    for node in next((n for n in part(main).iter() if n.tag.endswith("}" + list_tag)), ElementTree.Element("x")):
        target = links.get(node.get(f"{_R}id"), "")
        if target:
            out.append((node.get("name") or "", posixpath.normpath(posixpath.join("/", base, target)).lstrip("/")))
    return out


def _paragraphs(root, p_tag: str, t_tag: str) -> str:
    lines = []
    for node in root.iter():
        if node.tag == p_tag:
            lines.append([])
        elif node.tag == t_tag and lines:
            lines[-1].append(node.text or "")
    return "\n".join(line for line in map("".join, lines) if line.strip())


def _within(node):
    """`node`'s children, with what a content control or custom markup holds in its place."""
    for child in node:
        if child.tag in (f"{_W}sdt", f"{_W}sdtContent", f"{_W}customXml"):
            yield from _within(child)
        else:
            yield child


def _word_paragraph(p) -> str:
    out, left = [], [p]
    while left:
        node = left.pop()
        # its format (tab stops), text deleted or moved elsewhere, a text box's second copy for older readers
        if node.tag in (f"{_W}pPr", f"{_W}del", f"{_W}moveFrom", f"{_MC}Fallback"):
            continue
        if node.tag == f"{_W}t":
            out.append(node.text or "")
        elif node.tag == f"{_W}tab":
            out.append("\t")
        elif node.tag in (f"{_W}br", f"{_W}cr"):
            out.append("\n")
        left.extend(reversed(node))
    return "".join(out)


def _word_table(table, lines: list[str]) -> None:
    """A line per row; the tables inside a row's cells follow it, each with its own lines."""
    for row in _within(table):
        if row.tag != f"{_W}tr":
            continue
        cells, nested = [], []
        for cell in _within(row):
            if cell.tag == f"{_W}tc":
                blocks = list(_within(cell))
                cells.append(" ".join(_word_paragraph(b) for b in blocks if b.tag == f"{_W}p").strip())
                nested += [b for b in blocks if b.tag == f"{_W}tbl"]
        if any(cells) or not nested:
            lines.append(" | ".join(cells))
        for inner in nested:
            _word_table(inner, lines)


def _docx(root) -> str:
    body = root.find(f"{_W}body")
    lines = []
    for block in _within(body if body is not None else ()):
        if block.tag == f"{_W}p":
            lines.append(_word_paragraph(block))
        elif block.tag == f"{_W}tbl":
            _word_table(block, lines)
    return _clean("\n".join(lines))


def _string(node) -> str:
    """The text of a shared or an inline string, without its phonetic guide."""
    if node is None:
        return ""
    return "".join(t.text or "" for path in (f"{_S}t", f"{_S}r/{_S}t") for t in node.iterfind(path))


def _column(cell, following: int) -> int:
    """A cell's column from its reference ("C7": 2), or `following` when it states none."""
    stated = re.match(r"([A-Z]{1,3})[0-9]", cell.get("r") or "")
    if not stated:
        return following
    column = 0
    for letter in stated.group(1):
        column = column * 26 + ord(letter) - ord("A") + 1
    return column - 1


def _sheet(root, shared: list[str], room: list[int]) -> str:
    """A sheet's rows as lines of text. A file leaves its empty cells out, so each cell goes under its own column; a
    column that no row holds is not written. `room`: the characters the file's sheets may still give."""
    rows = []
    for row in root.iterfind(f"{_S}sheetData/{_S}row"):
        cells, following = {}, 0
        for c in row.iterfind(f"{_S}c"):
            kind, v = c.get("t"), c.find(f"{_S}v")
            if kind == "s" and v is not None and (v.text or "").isdigit() and int(v.text) < len(shared):
                text = shared[int(v.text)]
            elif kind == "inlineStr":
                text = _string(c.find(f"{_S}is"))
            elif kind == "b" and v is not None:
                text = "TRUE" if v.text == "1" else "FALSE"
            else:
                text = (v.text or "") if v is not None else ""
            column = _column(c, following)
            cells[column], following = text, column + 1
        if any(cells.values()):
            rows.append(cells)
    columns = sorted(set().union(*rows))
    place = {column: k for k, column in enumerate(columns, 1)}
    lines = []
    for cells in rows:
        width = place[max(cells)]
        room[0] -= sum(map(len, cells.values())) + 3 * width
        if room[0] < 0:
            raise ValueError(f"an Excel file's sheets hold more than {MAX_SHEETS_TEXT:,} characters")
        lines.append(" | ".join(cells.get(column, "") for column in columns[:width]))
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ text
def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\0", "")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _quoted(name: str) -> str:
    """A client-given name as one quoted line."""
    return '"' + re.sub(r"[\x00-\x1f\x7f]+", " ", name).replace('"', "'") + '"'


_FOOTER = "\n</document>"


def _search_result(part: dict) -> str:
    body = part.get("content")
    blocks = [{"type": "text", "text": body}] if isinstance(body, str) else body
    if not isinstance(blocks, list) or not all(isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
                                               for b in blocks):
        raise ValueError("a search_result block's content must be a list of text blocks")
    names = "".join(f" {key}={_quoted(part[key])}" for key in ("title", "source") if _given(part.get(key)))
    return f"<search_result{names}>\n" + "".join(b["text"] for b in blocks) + "\n</search_result>"


def _header(name: str, pages: int | None, context: str | None, read: str | None = None) -> str:
    head = (f"<document name={_quoted(name)}" + (f" pages=\"{pages}\"" if pages is not None else "") +
            (f" read=\"{read}\"" if read else "") + ">\n")
    return head + (f"<context>{context}</context>\n" if context else "")


def _wrap(name: str, pages: int | None, context: str | None, body: str, count: str = "") -> str:
    head = _header(name, pages, context)
    if count:
        head = head.replace(">\n", f" {count}>\n", 1)
    return head + body + _FOOTER


def _framed(name: str, pages: int, read: str | None, context: str | None, items: tuple) -> tuple:
    """A PDF's cached page items inside its document frame."""
    items = [dict(i) for i in items]
    head = _header(name, pages, context, read)
    if items and items[0]["type"] == "text":
        items[0]["text"] = head + items[0]["text"]
    else:
        items.insert(0, _text_item(head))
    if items[-1]["type"] == "text":
        items[-1]["text"] = items[-1]["text"].rstrip("\n") + _FOOTER
    else:
        items.append(_text_item("</document>"))
    return tuple(items)


def _text_item(text: str) -> dict:
    return {"type": "text", "text": text}
