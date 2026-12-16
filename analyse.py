"""Estimate review polarity with a hand-built binary word model."""

from collections import Counter
import numpy as np
import json
from report import OUT, run, save
from reviews import load


def main():
    train, test = load()
    vocab = sorted(
        w
        for w, n in Counter(w for words, _ in train for w in set(words)).items()
        if n >= 3
    )
    lookup = {w: i for i, w in enumerate(vocab)}

    def vector(words):
        a = np.zeros(len(vocab))
        for word in words:
            if word in lookup:
                a[lookup[word]] = 1
        return a

    X = np.stack([vector(words) for words, _ in train])
    y = np.array([label for _, label in train])
    T = np.stack([vector(words) for words, _ in test])
    truth = np.array([label for _, label in test])
    print(len(train), len(test), len(vocab))
    sigmoid = lambda z: 1 / (1 + np.exp(-z))
    w = np.zeros(len(vocab))
    b = 0
    history = []
    for step in range(300):
        error = sigmoid(X @ w + b) - y
        w -= 3 * (X.T @ error / len(y) + 0.0003 * w)
        b -= 3 * error.mean()
        history.append(np.mean(np.logaddexp(0, X @ w + b) - y * (X @ w + b)))
    # Publish aggregate coefficients so the browser can score new text locally.
    model = dict(bias=float(b), weights=dict(zip(vocab, w.round(10).tolist())))
    (OUT / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    scores = sigmoid(T @ w + b)
    runs = []
    for threshold in [0.35, 0.5, 0.65]:
        pred = scores >= threshold
        cm = np.bincount(2 * truth + pred, minlength=4).reshape(2, 2)
        tn, fp, fn, tp = cm.ravel()
        examples = []
        for sentence in [
            "great service",
            "not great service",
            "the food was terrible",
            "excellent battery life",
            "the movie was boring",
            "a surprisingly good film",
        ]:
            p = sigmoid(vector(sentence.split()) @ w + b)
            examples.append(
                [
                    sentence,
                    f"Positive probability · {p:.1%}",
                    "Positive" if p >= threshold else "Negative",
                ]
            )
        runs.append(
            run(
                str(threshold),
                [
                    round(100 * (tn + tp) / len(test), 2),
                    round(100 * tp / (tp + fp), 2),
                    round(100 * tp / (tp + fn), 2),
                ],
                "Actual rows and predicted columns",
                cm,
                ["Negative", "Positive"],
                ["Negative", "Positive"],
                examples,
                f"{fp} negative reviews were called positive. {fn} positive reviews were missed. The six inspection sentences are separate written probes.",
                history,
            )
        )
    save(["Cutoff", "Accuracy (%)", "Precision (%)", "Recall (%)"], runs)


if __name__ == "__main__":
    main()
