# Breast-cancer diagnosis with a neural network: a 2020 project, re-examined

[![CI](https://github.com/piotr-druzdzel/Deep-Learning-ANN-Classification-Cancer-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/Deep-Learning-ANN-Classification-Cancer-Prediction/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-ee4c2c)

In June 2020 I trained a small neural network on the Wisconsin breast-cancer data. It told malignant tumours from benign ones with **97% accuracy** on 114 patients it had not seen.

In 2026 I went back to find out what that number was worth. The 97% holds. Nearly everything around it turned out to be more interesting than the number: the labels were upside down, the result was one draw from a range of 91% to 100%, and the simplest model there is does better than the network.

![Dot plot of the accuracy of nine models in repeated cross-validation. Logistic regression is first with 97.8%, the 2020 neural network has 97.3%, a single question about one feature 88.9%.](images/models.png)

## In short

- **The labels were upside down.** The course file calls its label column `benign_0__mal_1`. In the data, 0 is malignant and 1 is benign. The notebook trusted the name, so every "malignant" in its report means benign. The accuracy is not affected; the two kinds of mistake swap places.
- **The 97% was one draw.** The same network, on the same 114 test patients, gets between 1 and 5 of them wrong depending only on its random starting weights. Over 200 different splits of the patients it scores between 91% and 100%.
- **It did not need a neural network.** A logistic regression with 31 parameters scores 97.8% in cross-validation. The network has 1,771, scores 97.3%, and loses in nine repeats out of ten. The authors of the data reported 97.5% in 1995, from a single plane through three features.
- **The network is too sure of itself.** Of its 15.5 mistakes per round, it makes 5.8 with more than 99% confidence; the logistic regression, 1.0 of 12.5. To catch 99 cancers in 100, the network has to raise a false alarm for 45% of the benign tumours. The logistic regression needs 13%.
- **Four cancers fool every model.** 501 of the 569 tumours are never misdiagnosed by any of the eight serious models. Four malignant ones are missed by all of them: by every measurement in the data, they look benign.
- **Ten features carry the diagnosis.** The ten "worst" values, which describe the largest cell nuclei of each sample, score 97.7% by themselves. All thirty score 97.8%.
- **160 patients are enough.** More patients of the same kind would not move the result.

Everything here runs in about three minutes on a laptop, without a GPU, and CI redraws every figure from the committed results.

## Contents

1. [June 2020](#june-2020)
2. [Finding 1: the labels were upside down](#finding-1-the-labels-were-upside-down)
3. [Finding 2: the 97% was one draw from a wide range](#finding-2-the-97-was-one-draw-from-a-wide-range)
4. [Finding 3: it did not need a neural network](#finding-3-it-did-not-need-a-neural-network)
5. [Finding 4: the network is too sure of itself](#finding-4-the-network-is-too-sure-of-itself)
6. [Finding 5: four cancers fool every model](#finding-5-four-cancers-fool-every-model)
7. [Finding 6: the largest nuclei carry the diagnosis](#finding-6-the-largest-nuclei-carry-the-diagnosis)
8. [Finding 7: 160 patients are enough](#finding-7-160-patients-are-enough)
9. [What I would tell myself in 2020](#what-i-would-tell-myself-in-2020)
10. [The data](#the-data)
11. [Run it yourself](#run-it-yourself)
12. [What changed in the code](#what-changed-in-the-code)
13. [Limits](#limits)
14. [References](#references)

## June 2020

The original project is kept as it was, in [legacy/2020](legacy/2020): the [notebook](legacy/2020/ANN_Classification_Cancer_Prediction.ipynb) and the data file it read.

- **Data:** `cancer_classification.csv` from a deep-learning course. 569 tumours, 30 measurements of their cell nuclei, one label.
- **Split:** 60% for training, 20% to decide when to stop, 20% for the test.
- **Network:** three hidden layers of 30, 20 and 10 units with 25% dropout, written in Keras. Early stopping with a patience of 100 epochs.
- **Result:** 111 of the 114 test patients diagnosed correctly, 97%. The whole notebook ran in 13 seconds.

This review is mostly about what the notebook missed, so it is fair to say first what it already did right:

- A validation set, separate from the test set, decided when to stop. In my [COVID-19 X-ray project](https://github.com/piotr-druzdzel/Deep-Learning-CNN-COVID-19) of the same month, the test set did that job.
- The scaler was fitted on the training data only.
- Dropout and early stopping were used against overfitting.
- It reported a confusion matrix and both error rates, not accuracy alone.

## Finding 1: the labels were upside down

The course file names its label column `benign_0__mal_1`: 0 for benign, 1 for malignant. The notebook took the name at its word and labelled its report accordingly.

The data say the opposite. I compared the course file with the original file of the UCI repository, where the diagnosis is a letter, M or B. The two files hold the same 569 tumours in the same order, with the same 30 numbers each. All 212 tumours marked M, malignant, are coded 0 in the course file. All 357 marked B are coded 1.

![Two overlapping histograms of the mean radius of the cell nuclei. The 357 tumours coded 1 in the course file have small nuclei and are benign in the original file. The 212 coded 0 have large nuclei and are malignant.](images/labels.png)

So the notebook's report has to be read the other way round:

| The 2020 report says | Test patients | What they were | Read correctly |
|:---|---:|:---|:---|
| "Benign", recall 0.98 | 43 | Malignant | 42 of 43 cancers found, 1 missed |
| "Malignant", recall 0.97 | 71 | Benign | 69 of 71 cleared, 2 false alarms |

The accuracy does not change, and here the two error rates happen to be close. The point is that the notebook could not have told me which mistake the network makes, and with a cancer test that is the question.

The notebook could have noticed. Two things in its own output did not fit:

- **The "malignant" class was the larger one**, 357 against 212. The documentation of the data gives 357 benign and 212 malignant.
- **Its own chart of correlations pointed the wrong way.** The larger and more irregular the nuclei, the *less* "malignant" the tumour: a correlation of −0.79 between the label and the worst concave points, −0.78 with the worst perimeter.

The pipeline of this repository reads the original file, where a letter says what a number can only suggest, and [a test](tests/test_data.py) checks the course file against it.

## Finding 2: the 97% was one draw from a wide range

The notebook fixed the random seed of the split, but not of the network. Running it again would have given another number. I ran its recipe again, many times, in two ways.

![Two bar charts of the number of test patients diagnosed wrongly out of 114. With the split of 2020 and thirty different starting weights: between 1 and 5. With two hundred different splits: between 0 and 10. The run of 2020, 3 wrong, sits in the middle of both.](images/lottery.png)

- **Same split, 30 different starting weights.** Between 1 and 5 of the 114 test patients are diagnosed wrongly: an accuracy between 95.6% and 99.1%. The run of 2020, with 3 wrong, was an average one.
- **200 different splits of the same patients.** Between 0 and 10 wrong: an accuracy between 91.2% and 100%. In 95% of the splits it lies between 93.9% and 100%.

A single test on 114 patients cannot say more than that. For 111 right out of 114, the 95% confidence interval runs from 92.5% to 99.1%. For 42 of 43 cancers found, it runs from 88% to 99.6%.

On one split, then, a difference of one percentage point between two models is one patient, and means nothing. The comparisons below use ten-fold cross-validation, repeated ten times, with the same folds for every model.

## Finding 3: it did not need a neural network

<!-- results:start -->
Ten models, each trained and tested 100 times on the same folds (ten-fold cross-validation, repeated ten times). Means over the ten repeats.

| Model | Accuracy | Cancers missed, of 212 | False alarms, of 357 | AUC |
|:---|---:|---:|---:|---:|
| Logistic regression | 97.8% | 8.5 | 4.0 | 0.995 |
| Support-vector machine | 97.4% | 7.7 | 6.9 | 0.995 |
| **The 2020 network, best weights kept** | 97.4% | 8.8 | 6.2 | 0.989 |
| **The 2020 neural network** | 97.3% | 9.4 | 6.1 | 0.988 |
| Nearest neighbours | 96.7% | 15.2 | 3.6 | 0.986 |
| Gradient boosting | 96.7% | 12.2 | 6.7 | 0.992 |
| A plane through three features (1995) | 96.5% | 15.4 | 4.7 | 0.991 |
| Random forest | 96.2% | 12.7 | 8.8 | 0.990 |
| One question about one feature | 88.9% | 40.4 | 22.7 | 0.887 |
| Always answer "benign" | 62.7% | 212.0 | 0.0 | 0.500 |

The same test for a logistic regression that is given only some of the features:

| Logistic regression on | Features | Accuracy | Cancers missed, of 212 | False alarms, of 357 | AUC |
|:---|---:|---:|---:|---:|---:|
| All thirty features | 30 | 97.8% | 8.5 | 4.0 | 0.995 |
| The ten "worst" features (largest nuclei) | 10 | 97.7% | 9.1 | 4.0 | 0.992 |
| The three features of the 1995 plane | 3 | 96.5% | 15.4 | 4.7 | 0.991 |
| The ten means | 10 | 93.8% | 22.3 | 13.1 | 0.984 |
| Size only: radius, perimeter, area (mean and worst) | 6 | 92.8% | 27.4 | 13.6 | 0.979 |
| The ten standard errors | 10 | 87.6% | 49.7 | 20.7 | 0.942 |
<!-- results:end -->

- **The logistic regression wins.** It beats the 2020 network in nine of the ten repeats, with 31 parameters against 1,771. On the 200 splits of Finding 2 it is better in 98, the network in 31, and they tie in 71.
- **No model is more accurate.** The support-vector machine comes closest: it misses slightly fewer cancers, at the price of more false alarms. The forests and the boosted trees are a point behind.
- **None of the models was tuned.** These are default settings. The claim is not that a logistic regression is the best possible model here, but that the simplest one is at least as good as the network.

The data came with a hint. The file that documents it, written by its authors in November 1995, says:

> sets are linearly separable using all 30 input features [...] best predictive accuracy obtained using one separating plane in the 3-D space of Worst Area, Worst Smoothness and Mean Texture. Estimated accuracy 97.5% using repeated 10-fold crossvalidations.

A problem that a plane can solve does not need three hidden layers. Both statements check out: a logistic regression with next to no regularisation separates all 569 tumours without a mistake, and one restricted to the authors' three features scores 96.5% on new patients. I had not read that file in 2020.

## Finding 4: the network is too sure of itself

The notebook used early stopping with a patience of 100 epochs. Keras' `EarlyStopping` then returns the weights of the *last* epoch, 100 epochs past the best one, unless `restore_best_weights=True` is set. It was not.

![Line chart of training and validation loss over 192 epochs. The validation loss is lowest at epoch 92, and the weights that were kept are those of epoch 192, where the training loss has fallen further and the validation loss has risen.](images/training.png)

Over the 30 runs of Finding 2, the best epoch was the 98th on average, and the weights kept were those of the 198th. The accuracy hardly notices (97.0% against 97.3% with the best weights), which is why I did not notice either. What changes is how sure the network is.

![Bar chart of wrong diagnoses among 569 patients. Logistic regression: 12.5, of which 1.0 with more than 99% confidence. The 2020 network with its best weights: 15.0, of which 3.5. The 2020 network as trained in 2020: 15.5, of which 5.8.](images/confidence.png)

- **The network as trained in 2020** is "sure" (above 99% or below 1%) about 90% of its answers. Of its 15.5 wrong diagnoses per round, it is sure about 5.8.
- **With the best weights restored:** 3.5 of 15.0.
- **The logistic regression** is sure about 73% of its answers, and about 1.0 of its 12.5 mistakes.

This matters as soon as the threshold matters, and for a cancer test it does. The notebook noted that the data were "quite balanced", concluded that accuracy "can be a good measure", and used the default threshold of 50%. But a missed cancer and a false alarm do not cost the same.

![Two curves of malignant tumours missed against benign tumours called malignant, for every threshold. At the 50% threshold both models miss about 4% of the cancers. To miss only 1%, the logistic regression flags 13% of the benign tumours and the 2020 network 45%.](images/thresholds.png)

| | Logistic regression | The 2020 network |
|:---|---:|---:|
| At the threshold of 50%: cancers missed, of 212 | 8.5 | 9.4 |
| At the threshold of 50%: false alarms, of 357 | 4.0 | 6.1 |
| Threshold needed to catch 99 cancers in 100 | 0.06 | 0.0001 |
| False alarms at that threshold, of 357 | 47 (13%) | 162 (45%) |

The network pushes its answers so far towards 0 and 1 that, to catch the last cancers, the threshold has to drop to one in ten thousand, and almost half of the benign tumours come with it.

## Finding 5: four cancers fool every model

The eight serious models (everything in the table except the two baselines) make their mistakes on the same tumours.

![Scatter plot of all 569 tumours on the two main directions of variation of their 30 measurements. Benign and malignant tumours form two clouds that touch. The misdiagnosed tumours lie where the clouds meet, and four malignant ones lie inside the benign cloud.](images/hard-cases.png)

- **501 of the 569 tumours** are never diagnosed wrongly by any of the eight models, in any of the ten repeats.
- **44** are usually wrong for at least one model; 25 of them are malignant.
- **4** are usually wrong for all eight, and all four are cancers that every model calls benign.

Those four do not look like cancers in this data. One of them sits at the median of the benign tumours on three of the strongest measurements, the worst perimeter, area and concave points (44th to 53rd percentile). The others lie between the 66th and the 95th percentile of the benign tumours, far below a typical malignant one.

This is why every good model ends up between 96% and 98%. The ceiling is in the measurements, not in the model. Whatever marks these four as malignant is not among the thirty numbers.

## Finding 6: the largest nuclei carry the diagnosis

The thirty features are ten measurements of the cell nuclei, each summarised three ways: the mean over the nuclei of the sample, its standard error, and the "worst" value, which is the mean of the three largest.

![Heat map of the AUC of each of the thirty features used alone, ten measurements by three summaries. The worst perimeter, radius, area and concave points reach 0.97 to 0.98. The standard errors of texture, smoothness and symmetry are near 0.5.](images/features.png)

- **One number is nearly enough.** The worst perimeter alone separates the classes with an AUC of 0.975.
- **The "worst" values do the work.** A logistic regression on those ten features scores 97.7%, against 97.8% for all thirty (second table of Finding 3). The ten means score 93.8%, and the ten standard errors 87.6%.
- **Much is said three times.** Radius, perimeter and area measure the same thing: the mean radius and the mean perimeter correlate at 0.998. Of the 435 pairs of features, 21 correlate above 0.9.

It makes sense that the largest nuclei decide. A sample is suspicious because of its most abnormal cells, not because of its average ones.

## Finding 7: 160 patients are enough

![Line chart of accuracy against the number of patients used for training, from 20 to 455. The logistic regression rises from 92.8% to 97.7% at 160 patients and stays there. The 2020 network rises from 84.1% to 96.8%.](images/learning.png)

- **The logistic regression** reaches 97.7% with 160 patients, and 97.9% with 455. With only 20 patients it already scores 92.8%.
- **The network** needs more data to say the same thing: 84.1% with 20 patients, 95.8% with 160, 96.8% with 455.

More patients of the same kind would not help. The last two percent are the tumours of Finding 5, and they need another kind of information, not more of this one.

## What I would tell myself in 2020

1. **Check the label against something you know about the world.** Which class is larger? Do tumours with bigger nuclei come out as more malignant? Two minutes would have caught a column name that was wrong.
2. **Read the documentation of the data.** The answer to "does this need a neural network?" was in the file header, written in 1995.
3. **Try the simplest model first**, and keep it as the bar that everything else has to clear.
4. **Fix every seed, and then vary it on purpose.** One run is an anecdote. Thirty runs are a result.
5. **Ask which mistake matters**, and choose the threshold for it. Accuracy at 50% answers a question nobody asked.
6. **Look at the mistakes, not only at their number.** That four cancers fool every model says more about the problem than the second decimal of any score.
7. **Know what a library does by default.** `EarlyStopping` without `restore_best_weights` does not return the best model.

## The data

Wisconsin Diagnostic Breast Cancer (WDBC): 569 breast masses sampled by fine-needle aspiration, 357 benign and 212 malignant. For each, the cell nuclei were measured on a digitised image. The data were created at the University of Wisconsin by William Wolberg, Nick Street and Olvi Mangasarian, and donated to the UCI Machine Learning Repository in November 1995.

- **In this repository:** [data/wdbc.data](data/wdbc.data) and [data/wdbc.names](data/wdbc.names), the two original files, unchanged.
- **Licence:** CC BY 4.0.
- **Citation:** Wolberg, Mangasarian, Street and Street (1993). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository. [doi:10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B).
- **The course file** of 2020, in [legacy/2020](legacy/2020), holds the same numbers with a header and the misnamed label column.

## Run it yourself

You need [uv](https://docs.astral.sh/uv/). No GPU, and no download: the data is in the repository.

```bash
uv sync --locked
make experiments   # all seven experiments                    (3 minutes on a laptop)
make figures       # redraws every figure in images/
make report        # writes the results tables into this README
make ci            # lint, strict types, tests, and the check that README and results agree
```

Or one experiment at a time: `uv run cancer-ann run labels`, `replay`, `lottery`, `compare`, `decisions`, `features` or `learning`.

### Layout

```
legacy/2020/             the original notebook and its data file, untouched
data/                    the original UCI files
src/cancer_ann/
  data.py                reading the original file; the check of the course file's labels
  network.py             the 2020 network in PyTorch, trained the way Keras trained it
  models.py              the ten models of the comparison
  evaluate.py            scores, intervals, repeated cross-validation on shared folds
  experiments.py         the seven experiments
  figures.py             every figure of this page
  report.py              the results tables of this page
results/                 every number, as JSON; every prediction and curve, as CSV
images/                  the figures
tests/                   42 tests
```

## What changed in the code

| 2020 | 2026 |
|:---|:---|
| One notebook, run top to bottom by hand | A package with a command line; each experiment is one command |
| A course CSV with a misnamed label | The original file, where the diagnosis is a letter |
| Keras, no version recorded | PyTorch and scikit-learn, every dependency locked |
| One split, one run, no seed for the network | 30 starting weights, 200 splits, 100 cross-validation folds per model |
| The network alone | Ten models on the same folds, from "always benign" upwards |
| The weights of the last epoch | Both the last and the best, compared |
| Accuracy at a threshold of 50% | Cancers missed and false alarms at every threshold, with intervals |
| No tests | 42 tests, linting, strict typing, CI |

## Limits

- **One group, one decade.** 569 patients, collected by one group in the early 1990s and measured with one method. The numbers say what is possible on this data, not in a clinic today.
- **The models are not tuned.** With tuning, single models might gain a few tenths of a percentage point. The order of the top four is within that margin.
- **The thresholds are descriptive.** The threshold that catches 99 cancers in 100 was read off the same predictions it is reported for. On new patients it would catch slightly fewer.
- **"Sure" is a choice.** Counting an answer above 99% or below 1% as sure is my definition. Other cut-offs give other counts, in the same order.
- **The replay is not the original run.** The network of 2020 was not saved and had no seed, so its exact weights are gone. The replay uses the same split, recipe and data in PyTorch, and the result of 2020 lies in the middle of its range.
- **None of this is a medical device**, and nothing here should be used to diagnose anyone.

## References

- Street, Wolberg, Mangasarian. *Nuclear feature extraction for breast tumor diagnosis.* IS&T/SPIE International Symposium on Electronic Imaging: Science and Technology, volume 1905, pages 861-870, 1993.
- Mangasarian, Street, Wolberg. *Breast cancer diagnosis and prognosis via linear programming.* Operations Research 43(4), pages 570-577, 1995.
- Wolberg, Mangasarian, Street, Street. *Breast Cancer Wisconsin (Diagnostic).* UCI Machine Learning Repository, 1993. doi:10.24432/C5DW2B.
