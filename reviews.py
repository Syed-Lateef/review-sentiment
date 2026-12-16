"""Fetch the original UCI archive and verify its content before parsing it."""

from pathlib import Path
import urllib.request, hashlib, zipfile, re

URL = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"


def load():
    path = Path(__file__).parent / "cache/reviews.zip"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"
    )
    unique = {}
    with zipfile.ZipFile(path) as f:
        for name in ["yelp", "amazon_cells", "imdb"]:
            for line in (
                f.read("sentiment labelled sentences/" + name + "_labelled.txt")
                .decode()
                .strip()
                .split("\n")
            ):
                text, label = line.rsplit("\t", 1)
                words = tuple(re.findall("[a-z]+(?:'[a-z]+)?", text.lower()))
                if words:
                    unique.setdefault(words, int(label))
    rows = sorted(
        unique.items(), key=lambda r: hashlib.sha256(" ".join(r[0]).encode()).digest()
    )
    return rows[500:], rows[:500]
