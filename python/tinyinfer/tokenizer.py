# DRAFT - research code, results unreviewed.
"""Tokenizer glue: the model's own tokenizer.json run by the `tokenizers` library (BPE is not reimplemented)."""
from pathlib import Path

import tokenizers


class Tokenizer:
    def __init__(self, model_dir):
        self._tok = tokenizers.Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))

    def encode(self, text):
        return self._tok.encode(text).ids

    def decode(self, ids):
        return self._tok.decode(ids, skip_special_tokens=False)
