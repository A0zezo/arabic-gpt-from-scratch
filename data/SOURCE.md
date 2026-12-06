# Corpus source

The training corpus is classical Arabic prose in the public domain, downloaded from
Arabic Wikisource (`ar.wikisource.org`) on **2026-12-06**.

| Part | Wikisource page | Characters (raw wikitext) |
|---|---|---|
| ألف ليلة وليلة - الجزء الأول | https://ar.wikisource.org/wiki/ألف_ليلة_وليلة/الجزء_الأول | 142,396 |
| ألف ليلة وليلة - الجزء الثاني | https://ar.wikisource.org/wiki/ألف_ليلة_وليلة/الجزء_الثاني | 122,273 |
| ألف ليلة وليلة - الجزء الثالث | https://ar.wikisource.org/wiki/ألف_ليلة_وليلة/الجزء_الثالث | 354,911 |
| ألف ليلة وليلة - الجزء الرابع | https://ar.wikisource.org/wiki/ألف_ليلة_وليلة/الجزء_الرابع | 63,500 |
| كليلة ودمنة (19 subpages, e.g.) | https://ar.wikisource.org/wiki/كليلة_ودمنة/باب_الأسد_والثور_وهو_أول_الكتاب | 246,595 total |

Fetched through the MediaWiki API:

```
https://ar.wikisource.org/w/api.php?action=query&prop=revisions&rvslots=main&rvprop=content&format=json&titles=...
```

`scripts/fetch_corpus.py` in this repo is the exact downloader used; it writes
`data/corpus.txt`.

Both works are long out of copyright: *One Thousand and One Nights* in its Arabic
recension and Ibn al-Muqaffa's *Kalila wa-Dimna* (8th century).

## Cleaning applied

Minimal and mechanical, all in `scripts/fetch_corpus.py`:

- removed MediaWiki templates `{{...}}`, `<ref>` blocks and HTML tags
- unwrapped wiki links `[[page|label]]` -> `label`, removed external links and bold/italic quotes
- dropped table/parameter lines (`|`), file captions and volume-header lines (`----`, `>>`)
- collapsed runs of spaces and blank lines, stripped trailing spaces
- kept the text as-is otherwise: no diacritics removed, no spelling or punctuation changes,
  no modernisation, no reordering

Result: 915,475 characters, 174,417 words.
