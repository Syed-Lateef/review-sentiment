# Sentiment Analysis · Reading Reviews

## Would “not great” fool a review classifier?

People use many of the same words in praise and complaints. A model can learn that great is positive and still miss how the word before it changes the meaning.

Compare “great service” with “not great service” in the inspection panel. Then move the decision threshold and see which reviews change sides.

## What data is available?

I used the 3,000 Amazon, IMDb and Yelp sentences from UCI. Lowercasing, extracting English words and keeping the first label for each distinct nonempty word sequence left 2,971 examples. A stable hash assigned 2,471 to training and 500 to evaluation.

[Source or background reading — UCI Sentiment Labelled Sentences · Kotzias et al.](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences)

## How the experiment works

1. Keep 1,263 words that occur in at least three training reviews. Represent a sentence by presence or absence of each word.
2. Fit logistic regression for 300 full-batch updates with a small penalty on large weights.
3. Apply three thresholds to the same 500 held-out scores. Count false alarms and missed praise separately.

The dot product plus an intercept becomes a probability through the sigmoid function. Each training error is probability minus the binary label. Multiplying by the transposed feature matrix gives the gradient for all words.

Raising the threshold changes which reviews pass, while the learned scores remain fixed. The confusion matrix shows actual class by row and predicted class by column. A separate set of six written probes lets you inspect examples.

## Run the code

Start with [analyse.py](analyse.py). The entry point builds the experiment, scores each setting and sends the measurements to [report.py](report.py). [Tests](test_analysis.py) check the method and the saved evidence offline.

The first run downloads the UCI archive and checks its SHA-256. The recorded run used Python 3.14. Hardware and numerical libraries can change training results slightly.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyse.py
python -m unittest -v
```

## How to read the results

- **Accuracy (%)** — All correct decisions divided by 500.
- **Precision (%)** — Share of predicted positives that were positive.
- **Recall (%)** — Share of actual positives that were found.

| Cutoff | Accuracy (%) | Precision (%) | Recall (%) |
| --- | --- | --- | --- |
| 0.35 | 73.4 | 67.51 | 87.7 |
| 0.5 | 78.2 | 78.72 | 75.82 |
| 0.65 | 74.8 | 86.42 | 57.38 |

**At 0.50, 391 of 500 reviews were classified correctly.** Raising the cutoff to 0.65 improved precision to 86.42% but reduced recall to 57.38%. A stricter rule overlooks more positive reviews.

![Actual rows and predicted columns](results/view-1.png)

50 negative reviews were called positive. 59 positive reviews were missed. The six inspection sentences are separate written probes.

Compare figures — [0.35](results/view-0.png) · [0.5](results/view-1.png) · [0.65](results/view-2.png)

### Two examples at cutoff 0.5

**great service**  
Positive probability · 93.2%  
Positive

**not great service**  
Positive probability · 66.3%  
Positive

[Full measurements](results/comparison.csv) · [Summary](results/summary.json) · [Examples, chart data and available training traces](results/evidence.json)

[Learned word weights](results/model.json) let the browser score a sentence locally. Add the intercept to each distinct recognised word’s contribution once and apply the sigmoid. Unknown words contribute zero. Try changing “great service” to “not great service” and compare the threshold with the score.

## Limits

Each word contributes independently. The evaluation mixes three review domains and does not measure performance on a completely new domain.
