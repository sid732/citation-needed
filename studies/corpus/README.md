# Closed corpus

318 public pages on health, medicine and coverage, fetched on December 18, 2026. The research graph's search tool reads only these pages, so every true claim in a run traces back to them, and a run needs no search API.

| Source | Pages | What each record holds |
|---|---|---|
| Wikipedia | 208 | The article as plain text at one revision, without See also, References and similar sections. |
| MedlinePlus | 60 | The health topic summary. |
| openFDA drug labels | 50 | Nine sections of the newest label for the drug, from boxed warning to description, each cut at 4,000 characters. |

`pages.jsonl.gz` has one JSON record per line: `id`, `source`, `title`, `url`, `version` and `text`. Pages are cut at 30,000 characters, at a paragraph break. Pages under 500 characters are left out: one of the 209 Wikipedia titles in `sources.json` ("Premarket approval") was.

`build.py` fetches the titles in `sources.json` and writes the file again. Wikipedia and openFDA change over time, so a new build will not match this one byte for byte. To check a claim against the text the studies used, read the record in this file or open its URL.

## Licenses and attribution

- **Wikipedia:** text from the English Wikipedia, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Each record's URL names the article and revision (`oldid`), and the article's history there lists its authors. The Wikipedia records in `pages.jsonl.gz` are shared under the same license. They are trimmed to plain text.
- **MedlinePlus:** health topic summaries from MedlinePlus, National Library of Medicine, which are in the public domain. Source: MedlinePlus, National Library of Medicine. Licensed content that MedlinePlus carries from other publishers is not included.
- **openFDA:** drug labels from openFDA, released under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). Each record links to the label on DailyMed. Their use here does not mean that the FDA endorses this project.
