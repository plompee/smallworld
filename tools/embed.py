"""Embed 20,000 WordNet nouns. Only needed to recreate data/, not to use the library.

pip install llama-cpp-python wordfreq numpy
python tools/embed.py WORDNET_FOLDER nomic-embed-text-v1.5.gguf      (about 10 minutes)

Each noun is embedded together with its definition, for example
"robin: small Old World songbird with a reddish breast".
"""

import sys
from pathlib import Path

import numpy as np
from llama_cpp import LLAMA_POOLING_TYPE_MEAN, Llama
from wordfreq import zipf_frequency

COUNT, DIMENSIONS = 20_000, 128  # this model is trained so that the first numbers matter most


def nouns(folder):
    """(frequency, word, category, definition, is_name), most frequent first."""
    glosses = {}
    for line in (folder / "data.noun").read_text().splitlines():
        if line[0] != " ":
            head, gloss = line.split(" | ", 1)
            parts = head.split()
            spelling = {w for w in parts[4 : 4 + 2 * int(parts[3], 16) : 2]}
            glosses[parts[0]] = (int(parts[1]), gloss.split(";")[0].split(' "')[0].strip(), spelling)
    rows = []
    for line in (folder / "index.noun").read_text().splitlines():
        if line[0] == " ":
            continue
        parts = line.split()
        word = parts[0]
        # The first listed sense is the most common one.
        category, gloss, spelling = glosses[parts[-int(parts[2])]]
        if word.isascii() and word.isalpha() and len(word) > 2:
            rows.append((zipf_frequency(word, "en"), word, category, gloss, word not in spelling))
    return sorted(rows, reverse=True)[:COUNT]


def order():
    """The file is shuffled, so that any part of it is a fair sample."""
    return np.random.default_rng(0).permutation(COUNT)


def main():
    model = Llama(sys.argv[2], embedding=True, n_ctx=2048, n_batch=1024, n_ubatch=1024, n_threads=4,
                  n_threads_batch=4, pooling_type=LLAMA_POOLING_TYPE_MEAN, verbose=False)
    texts = [f"clustering: {word}: {gloss}" for _, word, _, gloss, _ in nouns(Path(sys.argv[1]))]
    vectors = []
    for i in range(0, len(texts), 16):
        vectors += model.embed(texts[i : i + 16])
        if i % 1600 == 0:
            print(i, flush=True)
    vectors = np.array(vectors, dtype=np.float32)[:, :DIMENSIONS]
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    # Signed bytes take a quarter of the space of float32.
    small = np.round(vectors / np.abs(vectors).max() * 127).astype(np.int8)
    small[order()].tofile("data/nouns-20000x128.i8")


if __name__ == "__main__":
    main()
