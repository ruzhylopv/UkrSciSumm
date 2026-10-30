"""Shared code for the UkrSciSumm data pipeline (scripts/) and notebooks.

  pipeline  data layers, step plumbing: which docs are in silver, quarantine, diagnostics.json
  storage   JSON and page-per-line JSONL files, the joined document text that structure offsets point into
  pdf       pdftotext wrapper
  glyphs    repair of fonts that map Cyrillic to shifted codepoints
  text      whitespace, Cyrillic checks, name trimming, transliteration, Ukrainian month names
  degrees   Ukrainian degree levels, specialty codes and their branches of science
"""
