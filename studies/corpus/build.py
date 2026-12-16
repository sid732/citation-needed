"""Build the closed corpus for the studies.

Fetches the pages listed in sources.json and writes pages.jsonl.gz next to this file:
Wikipedia articles at the revision current when fetched, MedlinePlus health topic
summaries, and FDA drug labels from openFDA. Each record keeps its URL and version, so a
page can be traced back to the exact text it came from.

usage: uv run python -m studies.corpus.build
"""

import gzip
import html
import json
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

HERE = Path(__file__).parent
OUT = HERE / "pages.jsonl.gz"
AGENT = "citation-needed-corpus/0.1"
MAX_CHARS = 30_000
_DROP_SECTIONS = {
    "see also",
    "references",
    "notes",
    "further reading",
    "external links",
    "sources",
    "bibliography",
    "citations",
    "footnotes",
}
_FDA_SECTIONS = [
    ("boxed_warning", "Boxed warning"),
    ("indications_and_usage", "Indications and usage"),
    ("dosage_and_administration", "Dosage and administration"),
    ("dosage_forms_and_strengths", "Dosage forms and strengths"),
    ("contraindications", "Contraindications"),
    ("warnings_and_cautions", "Warnings and precautions"),
    ("adverse_reactions", "Adverse reactions"),
    ("clinical_studies", "Clinical studies"),
    ("description", "Description"),
]


def get(url: str, pause: float = 1.5) -> bytes:
    for attempt in range(6):
        request = urllib.request.Request(url, headers={"User-Agent": AGENT})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body: bytes = response.read()
            time.sleep(pause)
            return body
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 5:
                raise
            wait = float(error.headers.get("Retry-After") or 0) or 15 * (attempt + 1)
            print(f"  {error.code}, waiting {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)
        except OSError as error:
            if attempt == 5:
                raise
            print(f"  retry after {error}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def trim(text: str, limit: int = MAX_CHARS) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) <= limit:
        return text
    cut = text.rfind("\n\n", 0, limit)
    return text[: cut if cut > limit // 2 else limit].rstrip()


def wikipedia(title: str) -> dict[str, Any] | None:
    params = {
        "action": "query",
        "prop": "extracts|revisions",
        "rvprop": "ids",
        "explaintext": "1",
        "exsectionformat": "wiki",
        "redirects": "1",
        "titles": title,
        "format": "json",
        "formatversion": "2",
    }
    data = json.loads(get("https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)))
    page = data["query"]["pages"][0]
    if page.get("missing") or not page.get("extract"):
        return None
    kept: list[str] = []
    skipping = False
    for line in page["extract"].splitlines():
        heading = re.fullmatch(r"(=+)\s*(.*?)\s*=+", line.strip())
        if heading:
            level, name = len(heading.group(1)), heading.group(2)
            if level == 2:
                skipping = name.lower() in _DROP_SECTIONS
            if not skipping:
                kept.append(f"\n{name}\n")
            continue
        if not skipping:
            kept.append(line)
    revision = page["revisions"][0]["revid"]
    name = page["title"]
    return {
        "id": f"wikipedia:{name}",
        "source": "wikipedia",
        "title": name,
        "url": "https://en.wikipedia.org/w/index.php?"
        + urllib.parse.urlencode({"title": name, "oldid": revision}),
        "version": f"revision {revision}",
        "text": trim("\n".join(kept)),
    }


def _plain(fragment: str) -> str:
    fragment = re.sub(r"<li[^>]*>", "\n- ", fragment)
    fragment = re.sub(r"</?(p|ul|ol|h\d)[^>]*>", "\n\n", fragment)
    fragment = re.sub(r"<[^>]+>", "", fragment)
    lines = [" ".join(line.split()) for line in html.unescape(fragment).splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def medlineplus(title: str) -> dict[str, Any] | None:
    params = {"db": "healthTopics", "term": f'title:"{title}"', "retmax": "10"}
    root = ElementTree.fromstring(
        get("https://wsearch.nlm.nih.gov/ws/query?" + urllib.parse.urlencode(params))
    )
    for doc in root.iter("document"):
        fields: dict[str, str] = {}
        for content in doc.iter("content"):
            fields.setdefault(content.get("name", ""), content.text or "")
        name = _plain(fields.get("title", ""))
        if name.lower() != title.lower() or not fields.get("FullSummary"):
            continue
        return {
            "id": f"medlineplus:{name}",
            "source": "medlineplus",
            "title": name,
            "url": doc.get("url", ""),
            "version": time.strftime("fetched %Y-%m-%d"),
            "text": trim(_plain(fields["FullSummary"])),
        }
    return None


def fda_label(generic: str) -> dict[str, Any] | None:
    search = f'openfda.generic_name:"{generic}" AND _exists_:openfda.brand_name'
    url = "https://api.fda.gov/drug/label.json?" + urllib.parse.urlencode(
        {"search": search, "limit": "5"}
    )
    try:
        results = json.loads(get(url)).get("results", [])
    except OSError:
        return None
    results = [r for r in results if r.get("indications_and_usage")]
    if not results:
        return None
    label = max(results, key=lambda r: r.get("effective_time", ""))
    brand = label["openfda"]["brand_name"][0]
    parts = []
    for key, heading in _FDA_SECTIONS:
        if label.get(key):
            body = " ".join(label[key][0].split())
            parts.append(f"{heading}\n{trim(body, 4000)}")
    set_id = label.get("set_id", "")
    return {
        "id": f"fda:{generic}",
        "source": "fda",
        "title": f"{brand} ({generic}) drug label",
        "url": f"https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid={set_id}",
        "version": f"label effective {label.get('effective_time', '')}",
        "text": trim("\n\n".join(parts)),
    }


def main() -> int:
    sources = json.loads((HERE / "sources.json").read_text())
    pages: list[dict[str, Any]] = []
    seen: set[str] = set()
    cache_path = Path(tempfile.gettempdir()) / "citation-needed-corpus-cache.jsonl"
    cache: dict[str, dict[str, Any] | None] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            key, page = json.loads(line)
            cache[key] = page
    fetchers = [
        ("wikipedia", wikipedia),
        ("medlineplus", medlineplus),
        ("fda_labels", fda_label),
    ]
    for key, fetch in fetchers:
        for name in dict.fromkeys(sources[key]):
            if f"{key}:{name}" in cache:
                page = cache[f"{key}:{name}"]
            else:
                page = fetch(name)
                with cache_path.open("a") as f:
                    f.write(json.dumps([f"{key}:{name}", page], ensure_ascii=False) + "\n")
            if page is None or page["id"] in seen or len(page["text"]) < 500:
                print(f"skipped {key}: {name}", file=sys.stderr)
                continue
            seen.add(page["id"])
            pages.append(page)
            print(f"{len(pages):3} {page['id']} ({len(page['text'])} chars)", file=sys.stderr)
    lines = "".join(json.dumps(page, ensure_ascii=False) + "\n" for page in pages)
    with gzip.GzipFile(OUT, "wb", mtime=0) as f:
        f.write(lines.encode("utf-8"))
    print(f"wrote {len(pages)} pages to {OUT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
