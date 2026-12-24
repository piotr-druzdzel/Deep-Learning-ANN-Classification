# Breast-cancer diagnosis with a neural network: a 2020 project, re-examined

[![CI](https://github.com/piotr-druzdzel/Deep-Learning-ANN-Classification-Cancer-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/Deep-Learning-ANN-Classification-Cancer-Prediction/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-ee4c2c)

In June 2020 I trained a small neural network on the Wisconsin breast-cancer data. It told malignant tumours from benign ones with **97% accuracy** on 114 patients it had not seen.

In 2026 I went back to find out what that number was worth. The 97% holds. Nearly everything around it turned out to be more interesting than the number: the labels were upside down, the result was one draw from a range of 91% to 100%, and a model with 31 parameters scores at least as high as the network with its 1,771.

![Dot plot of the accuracy of nine models in repeated cross-validation, each with the interval of its difference to the logistic regression. Logistic regression is first with 97.8%, the support-vector machine has 97.6%, the 2020 neural network 97.1% with an interval that just reaches the regression, a single question about one feature 88.9%.](images/models.png)

## In short

- **The labels were upside down.** The course file calls its label column `benign_0__mal_1`. In the data, 0 is malignant and 1 is benign. The notebook trusted the name, so every "malignant" in its report means benign. The accuracy is not affected; the two kinds of mistake swap places.
- **The 97% was one draw.** The same network, on the same 114 test patients, gets between 1 and 5 of them wrong, depending only on the random seed of its training. Over 200 different splits of the patients it scores between 91% and 100%. The history of this repository had shown it already: one architecture, committed twice within five minutes, got 112 patients right and then 111.
- **It did not need a neural network.** A logistic regression with 31 parameters scores 97.8% in cross-validation. The network has 1,771 and scores 97.1%, averaged over five training seeds. The regression is ahead with every seed, by about four tumours out of 569. That lead is at the edge of what this many tumours can show, and it is enough to say that the network was not needed. The authors of the data reported 97.5% in 1995, from a single plane through three features.
- **The network is too sure of itself.** Of its 16.3 mistakes per round, it makes 4.9 with more than 99% confidence; the logistic regression, 1.0 of 12.5. To catch 99 cancers in 100, the network flags 168 of the 357 benign tumours and the regression 43. Those are medians, and the gap between them hangs on a handful of tumours.
- **Four cancers fool every model.** 494 of the 569 tumours are never misdiagnosed by any of the eight models. Four malignant ones are missed by all eight, every time. On the measurements that separate the classes best, two of them look like ordinary benign tumours, and the other two sit where the classes overlap.
- **Ten of the thirty features are enough.** The ten "worst" values (for each measurement, the mean of its three largest values in the sample) score 97.7% by themselves. All thirty score 97.8%.
- **The simple model needs fewer patients.** Trained on the same patients, the regression is ahead of the network at every size from 20 to 455, and it does at least as well with half as many.

Everything here runs in about a minute on a laptop with a dozen cores, without a GPU, and CI redraws every figure from the committed results.

## Contents

1. [June 2020](#june-2020)
2. [Finding 1: the labels were upside down](#finding-1-the-labels-were-upside-down)
3. [Finding 2: the 97% was one draw from a wide range](#finding-2-the-97-was-one-draw-from-a-wide-range)
4. [Finding 3: it did not need a neural network](#finding-3-it-did-not-need-a-neural-network)
5. [Finding 4: the network is too sure of itself](#finding-4-the-network-is-too-sure-of-itself)
6. [Finding 5: four cancers fool every model](#finding-5-four-cancers-fool-every-model)
7. [Finding 6: ten of the thirty features are enough](#finding-6-ten-of-the-thirty-features-are-enough)
8. [Finding 7: the simple model needs fewer patients](#finding-7-the-simple-model-needs-fewer-patients)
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
- **Result:** 111 of the 114 test patients diagnosed correctly, 97%. The whole notebook ran in 14 seconds.

This review is mostly about what the notebook missed, so it is fair to say first what it already did right:

- A validation set, separate from the test set, decided when to stop. In my [COVID-19 X-ray project](https://github.com/piotr-druzdzel/Deep-Learning-CNN-COVID-19) of the same month, the test set did that job.
- The scaler was fitted on the training data only.
- Dropout and early stopping were used against overfitting.
- It reported a confusion matrix and both error rates, not accuracy alone.

One caveat comes from the history of this repository. That evening the network was run at least four times, with three architectures, and each time the test set was looked at. The architecture that was kept is not the one with the best test score, so nothing suggests it was chosen by that score. But the test set was no longer untouched.

## Finding 1: the labels were upside down

The course file names its label column `benign_0__mal_1`: 0 for benign, 1 for malignant. The notebook took the name at its word and labelled its report accordingly.

The data say the opposite. I compared the course file with the original file of the UCI repository, where the diagnosis is a letter, M or B. The two files hold the same 569 tumours in the same order, with the same 30 numbers each. All 212 tumours marked M, malignant, are coded 0 in the course file. All 357 marked B are coded 1.

![Two overlapping histograms of the mean radius of the cell nuclei. The 357 tumours coded 1 in the course file have small nuclei and are benign in the original file. The 212 coded 0, hatched, have large nuclei and are malignant.](images/labels.png)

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

![Two bar charts of the number of test patients diagnosed wrongly out of 114. With the split of 2020 and thirty different training seeds: between 1 and 5. With two hundred different splits: between 0 and 10. The run of 2020, 3 wrong, sits in the middle of both.](images/lottery.png)

- **Same split, 30 different seeds.** The seed sets the starting weights, the order of the batches and the dropout; nothing else changes. Between 1 and 5 of the 114 test patients are diagnosed wrongly: an accuracy between 95.6% and 99.1%. The run of 2020, with 3 wrong, was in the middle.
- **200 different splits of the same patients**, each trained with its own seed. Between 0 and 10 wrong: an accuracy between 91.2% and 100%. In 198 of the 200 splits, at most 7 are wrong (93.9% or more).

The history of this repository had the evidence all along. Its four commits of 23 June 2020 are four runs on the same 114 test patients: 110, 112, 111 and 111 right. The second and the third are the same architecture, committed five minutes apart: 112 right, then 111 ([f9ec49a](https://github.com/piotr-druzdzel/Deep-Learning-ANN-Classification-Cancer-Prediction/commit/f9ec49a), [e0574bf](https://github.com/piotr-druzdzel/Deep-Learning-ANN-Classification-Cancer-Prediction/commit/e0574bf)).

A single test on 114 patients cannot say more than that. For 111 right out of 114, the 95% confidence interval runs from 92.5% to 99.1%. For 42 of 43 cancers found, it runs from 88% to 99.6%.

On one split, then, a difference of one percentage point between two models is one patient, and means nothing. The comparisons below use ten-fold cross-validation, repeated ten times, with the same folds for every model.

The replay is written in PyTorch, not in Keras. To see whether that matters, I also ran the notebook's own Keras code 30 times on the split of 2020 ([checks/keras_replay.py](checks/keras_replay.py), with Keras 3.16; the version of 2020 was not recorded). Keras gets between 1 and 5 of the 114 wrong, 3.6 on average, with its best epoch around the 100th. The replay gets between 1 and 5 wrong, 3.4 on average, with its best epoch around the 98th.

## Finding 3: it did not need a neural network

<!-- results:start -->
Ten models, each trained and tested 100 times on the same folds (ten-fold cross-validation, repeated ten times). The network is trained five times on every fold, with five seeds, and its rows are means over all of them. The last column is the difference in accuracy to the logistic regression, in percentage points, with the interval that 95% of ten thousand redraws of the 569 tumours fall in.

| Model | Accuracy | Cancers missed, of 212 | False alarms, of 357 | AUC | Against the regression |
|:---|---:|---:|---:|---:|---:|
| Logistic regression | 97.8% | 8.5 | 4.0 | 0.995 |  |
| Support-vector machine | 97.6% | 8.9 | 4.6 | 0.995 | −0.2 (−1.1 to +0.7) |
| **The 2020 network, best weights kept** | 97.2% | 9.9 | 6.2 | 0.988 | −0.6 (−1.3 to 0.0) |
| **The 2020 neural network** | 97.1% | 9.8 | 6.5 | 0.987 | −0.7 (−1.4 to 0.0) |
| Nearest neighbours | 96.7% | 15.2 | 3.6 | 0.986 | −1.1 (−2.4 to +0.2) |
| Gradient boosting | 96.7% | 12.2 | 6.7 | 0.992 | −1.1 (−2.4 to +0.1) |
| Logistic regression on the three features of 1995 | 96.5% | 15.4 | 4.7 | 0.991 | −1.3 (−2.7 to 0.0) |
| Random forest | 96.2% | 12.8 | 9.1 | 0.990 | −1.7 (−3.1 to −0.2) |
| One question about one feature | 88.9% | 40.4 | 22.7 | 0.887 | −8.9 (−11.0 to −6.8) |
| Always answer "benign" | 62.7% | 212.0 | 0.0 | 0.500 | −35.1 (−39.1 to −31.0) |

The same test for a logistic regression that is given only some of the features:

| Logistic regression on | Features | Accuracy | Cancers missed, of 212 | False alarms, of 357 | AUC |
|:---|---:|---:|---:|---:|---:|
| All thirty features | 30 | 97.8% | 8.5 | 4.0 | 0.995 |
| The ten "worst" values | 10 | 97.7% | 9.1 | 4.0 | 0.992 |
| The three features chosen in 1995 | 3 | 96.5% | 15.4 | 4.7 | 0.991 |
| The ten means | 10 | 93.8% | 22.3 | 13.1 | 0.984 |
| Size only: radius, perimeter, area (mean and worst) | 6 | 92.8% | 27.4 | 13.6 | 0.979 |
| One feature: the worst perimeter | 1 | 91.7% | 31.0 | 16.2 | 0.975 |
| The ten standard errors | 10 | 87.6% | 49.7 | 20.7 | 0.942 |
<!-- results:end -->

- **The logistic regression is ahead, and its lead is at the edge of what 569 tumours can show.** It scores 0.7 of a percentage point more than the network, about four tumours out of 569. It is ahead with each of the five seeds, by 0.5 to 1.0 points, and in 48 of the 50 runs. But all those runs look at the same 569 tumours. Drawing the tumours again with replacement, ten thousand times, puts the network between 1.4 points behind the regression and level with it (95% interval; the last column of the table gives it for every model). Taken one seed at a time, the interval includes zero for four seeds of the five.
- **It gets there with 31 parameters against 1,771.** That is the finding: a far simpler model scores at least as high.
- **No model scores higher.** The support-vector machine comes closest, with 97.6%. The forest and the boosted trees are a point or more behind.
- **None of the models was tuned.** The scikit-learn models run with their default settings, and the network is the recipe of 2020. The claim is not that a logistic regression is the best possible model here.
- **The network gets less data for its weights.** As in 2020, it sets a quarter of its training patients aside to decide when to stop; which quarter is one more thing the seed decides. Every other model learns from all of them.
- **The 200 splits of Finding 2 agree.** There the regression scores 0.6 of a point more on average. It is better in 98 splits, the network in 31, and they tie in 71. Those splits share the same patients too, so they are not 200 independent trials.

The data came with a hint. The file that documents it, dated November 1995 by its authors, lists these results:

> - sets are linearly separable using all 30 input features
> - best predictive accuracy obtained using one separating plane in the 3-D space of Worst Area, Worst Smoothness and Mean Texture. Estimated accuracy 97.5% using repeated 10-fold crossvalidations. Classifier has correctly diagnosed 176 consecutive new patients as of November 1995.

A problem that a plane can solve does not need three hidden layers. I had not read that file in 2020.

- **The first statement checks out here.** A logistic regression with next to no regularisation separates all 569 tumours without a mistake.
- **The second I can only approach.** The authors found their three features by an exhaustive search and placed the plane with a linear program. A plain logistic regression on the same three features scores 96.5% in my cross-validation.
- **The third is the one to envy.** 176 new patients in a row are a test that no cross-validation replaces.

## Finding 4: the network is too sure of itself

The notebook used early stopping with a patience of 100 epochs. Keras' `EarlyStopping` then returns the weights of the *last* epoch, 100 epochs past the best one, unless `restore_best_weights=True` is set. It was not.

![Line chart of training and validation loss over 192 epochs. The validation loss is lowest at epoch 92, and the weights that were kept are those of epoch 192, where the training loss has fallen further and the validation loss has risen.](images/training.png)

The chart shows one of the replays. The notebook's own run stopped at epoch 224, so its best epoch was the 124th. Over the 30 replays of Finding 2, the best epoch was the 98th on average, and the weights kept were those of the 198th. The accuracy hardly notices (97.0% against 97.3% with the best weights), which is why I did not notice either. What changes is how sure the network is.

![Bar chart of wrong diagnoses among 569 patients per round. Logistic regression: 12.5, of which 1.0 with more than 99% confidence. The 2020 network with its best weights: 16.1, of which 3.1. The 2020 network as trained in 2020: 16.3, of which 4.9.](images/confidence.png)

A round is one run of the cross-validation: every tumour diagnosed once, by a model that had not seen it.

- **The network as trained in 2020** is "sure" (above 99% or below 1%) about 88% of its answers. Of its 16.3 wrong diagnoses per round, it is sure about 4.9 (4.3 to 5.9, depending on the seed).
- **With the best weights restored:** 3.1 of 16.1.
- **The logistic regression** is sure about 73% of its answers, and about 1.0 of its 12.5 mistakes.

The network makes 3.9 more confident mistakes per round than the regression. When the tumours are drawn again, that number stays between 1.2 and 7.3 (95% interval).

The threshold is the other thing the notebook did not look at. It noted that the data were "quite balanced", concluded that accuracy "can be a good measure", and used the default threshold of 50%. But a missed cancer and a false alarm do not cost the same.

![Two panels. Above, the share of benign tumours that has to be flagged so that no more than a given share of the cancers is missed: the median run of each model, with a band for the middle half of its runs. At the 50% threshold both models miss 4 to 5% of the cancers; to miss fewer, the network has to flag more benign tumours than the regression. Below, the share flagged at the threshold that still catches 99 of 100 cancers, one mark per run: 11% to 20% for the logistic regression, median 12%, and 11% to 89% for the 2020 network, median 47%.](images/thresholds.png)

Suppose the test has to catch 99 cancers in 100, so that at most 2 of the 212 are missed. In each run I looked for the threshold that does it, and counted the benign tumours it flags. A run is one repeat of the cross-validation with one training seed: 10 runs for the regression, 50 for the network.

| | Logistic regression | The 2020 network |
|:---|---:|---:|
| At the threshold of 50%: cancers missed, of 212 | 8.5 | 9.8 |
| At the threshold of 50%: false alarms, of 357 | 4.0 | 6.5 |
| To catch 99 cancers in 100: false alarms, median of the runs | 43 (12%) | 168 (47%) |
| The fewest and the most in a run | 39 and 72 | 41 and 316 |
| The highest threshold that does it, in any run | 0.08 | 0.01 |

- **The network needs more false alarms** in 49 of its 50 runs, and with every seed: its median is 2.7 to 4.4 times the regression's, depending on the seed.
- **How much more is uncertain.** Such a threshold is set by the two or three cancers that a model scores lowest. When the tumours are drawn again, the network still needs more in more than nine redraws out of ten. But the gap then ranges from none to roughly ten times as many false alarms (95% interval).
- **Restoring the best weights helps and does not cure it:** the median falls from 168 to 129, still far above the regression's 43. The hundred extra epochs explain a part of the gap, not all of it.

## Finding 5: four cancers fool every model

Eight models are compared here: all but the two baselines. They are of six kinds, since two are logistic regressions and two are the network. They agree on most tumours.

![Scatter plot of all 569 tumours on the two main directions of variation of their 30 measurements, benign ones as dots and malignant ones as triangles. The two groups form clouds that touch. Most misdiagnosed tumours lie where the clouds meet; the four cancers that all eight models miss lie on the benign side.](images/hard-cases.png)

- **494 of the 569 tumours** are never diagnosed wrongly by any of the eight models, in any run.
- **44** are wrong most of the time for at least one model; 24 of them are malignant. Most of them trouble only some of the models: 13 are wrong for one model, 12 for two, 9 for three and 6 for four to six.
- **4** are wrong for all eight, every time. All four are cancers that every model calls benign.

The four measurements that separate the classes best are the worst perimeter, radius, area and concave points. The first three all measure the size of the largest nuclei. On these four, two of the cancers look like ordinary benign tumours: one sits at the benign median (44th to 53rd percentile of the benign tumours), the other between the 66th and the 73rd. The other two lie where the classes overlap, between the 86th and the 96th percentile of the benign. All four are in the lowest sixth of the malignant tumours.

One of the four does stand out elsewhere: it lies above 98% of the benign tumours on the standard errors of radius, area and perimeter. And a plane fitted to all 569 tumours puts all four on the right side, but that plane has seen their labels. Held out, none of the eight models finds them.

These four cost every model 4 mistakes per round, 0.7 of a percentage point. The rest of a model's mistakes are more its own: of the 11 tumours that the logistic regression usually gets wrong, 7 are usually right for at least one other model.

## Finding 6: ten of the thirty features are enough

The thirty features are ten measurements of the cell nuclei, each summarised three ways: the mean over the nuclei of the sample, its standard error, and the "worst" value, which is the mean of the three largest.

![Heat map of the AUC of each of the thirty features used alone, ten measurements by three summaries. The worst perimeter, radius, area and concave points reach 0.97 to 0.98. The standard errors of texture, smoothness and symmetry are near 0.5.](images/features.png)

- **The "worst" values do the work.** A logistic regression on those ten features scores 97.7%, against 97.8% for all thirty (second table of Finding 3). The ten means score 93.8%, and the ten standard errors 87.6%. For eight of the ten measurements, the "worst" value separates the classes better than the mean or the standard error.
- **One number ranks well and decides poorly.** The worst perimeter alone has an AUC of 0.975. A classifier built on it alone scores 91.7% and misses 31 of the 212 cancers.
- **Much is said three times.** Radius, perimeter and area measure the same thing: the mean radius and the mean perimeter correlate at 0.998. Of the 435 pairs of features, 21 correlate above 0.9.

One reading, which this data cannot test: a sample is suspicious because of its most abnormal cells, not because of its average ones.

## Finding 7: the simple model needs fewer patients

![Line chart of accuracy against the number of patients used for training, from 20 to 455, with narrow bands around both lines. The logistic regression rises from 93.1% to 97.7%. The 2020 network rises from 87.2% to 97.1% and stays below the regression at every size.](images/learning.png)

Each point is the mean of 200 random draws. In every draw, 114 patients are held out for the test, and the training sets are taken from the other 455, each one a part of the next larger. Both models learn from the same patients. As in 2020, the network sets a quarter of them aside to decide when to stop: of 20 patients, it learns from 15.

| Patients | Logistic regression | The 2020 network | The regression is ahead by |
|---:|---:|---:|---:|
| 20 | 93.1% | 87.2% | 5.8 points (5.2 to 6.5) |
| 40 | 94.8% | 91.1% | 3.7 points (3.2 to 4.2) |
| 80 | 96.2% | 93.8% | 2.4 points (2.0 to 2.8) |
| 160 | 96.9% | 95.6% | 1.4 points (1.1 to 1.6) |
| 320 | 97.4% | 96.8% | 0.7 points (0.5 to 0.8) |
| 455 | 97.7% | 97.1% | 0.6 points (0.5 to 0.8) |

- **The regression is ahead at every size.** None of the six intervals includes zero.
- **It does at least as well with half the patients.** With 20 patients it scores 1.9 points more than the network does with 40; with 40, 1.0 more than the network with 80; with 80, 0.7 more than the network with 160. With 160 it is level with the network at 320.
- **With 160 patients it is about where the network is with all 455:** 96.9% against 97.1%.

The intervals say how well 200 draws pin down their own mean. All the draws share the same 569 patients, and the curve stops at 455, so it does not say what more patients would bring.

## What I would tell myself in 2020

1. **Check the label against something you know about the world.** Which class is larger? Do tumours with bigger nuclei come out as more malignant? Two minutes would have caught a column name that was wrong.
2. **Read the documentation of the data.** The answer to "does this need a neural network?" was in its documentation, written in 1995.
3. **Try the simplest model first**, and keep it as the bar that everything else has to clear.
4. **Fix every seed, and then vary it on purpose.** One run is an anecdote. And thirty runs are only a start: an earlier version of this page read a learning curve from thirty draws to a tenth of a point, and the tenth turned out to be luck.
5. **Put an interval on a difference before calling it one.** Ahead in 48 runs out of 50 sounds like a win. Drawing the patients again says: probably, and by little.
6. **Ask which mistake matters**, and choose the threshold for it. Accuracy at 50% answers a question nobody asked.
7. **Look at the mistakes, not only at their number.** That four cancers fool every model says more about the problem than the second decimal of any score.
8. **Know what a library does by default.** `EarlyStopping` without `restore_best_weights` does not return the best model.

## The data

Wisconsin Diagnostic Breast Cancer (WDBC): 569 breast masses sampled by fine-needle aspiration, 357 benign and 212 malignant. For each, the cell nuclei were measured on a digitised image. The data were created at the University of Wisconsin by William Wolberg, Nick Street and Olvi Mangasarian. Their documentation is dated November 1995.

- **In this repository:** [data/wdbc.data](data/wdbc.data) and [data/wdbc.names](data/wdbc.names), the two original files as the UCI Machine Learning Repository serves them, unchanged.
- **Licence:** CC BY 4.0, as stated on the [page of the dataset at UCI](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).
- **Citation**, as that page asks for it: Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository. [doi:10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B).
- **The course file** of 2020, in [legacy/2020](legacy/2020), holds the same numbers with a header and the misnamed label column.
- **"Patients":** the file counts 569 samples, each with its own ID. It does not say that each is a different patient; I write "patients" for readability.

## Run it yourself

You need [uv](https://docs.astral.sh/uv/). No GPU, and no download: the data is in the repository.

```bash
uv sync --locked
make experiments   # all seven experiments     (a minute on a laptop with a dozen cores)
make figures       # redraws every figure in images/
make report        # writes the results tables into this README
make ci            # lint, strict types, tests, and the check that README and results agree
```

Or one experiment at a time: `uv run cancer-ann run labels`, `replay`, `lottery`, `compare`, `decisions`, `features` or `learning`.

Two things are worth knowing before you change anything:

- **The numbers in the prose are tested.** [tests/test_readme.py](tests/test_readme.py) reads them out of `results/` again. If you run the experiments on another machine and a number moves in its last digit, `make ci` tells you which sentence to update.
- **The comparison with Keras is separate**, because TensorFlow is not a dependency of this project: `make keras-check` installs it for that one script and takes two minutes.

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
checks/keras_replay.py   the notebook's own Keras code, run 30 times, to check the replay
results/                 every number, as JSON; every prediction and curve, as CSV
images/                  the figures
tests/                   60 tests
```

## What changed in the code

| 2020 | 2026 |
|:---|:---|
| One notebook, run top to bottom by hand | A package with a command line; each experiment is one command |
| A course CSV with a misnamed label | The original file, where the diagnosis is a letter |
| Keras, no version recorded | PyTorch and scikit-learn, every dependency locked |
| One split, one run, no seed for the network | 30 seeds, 200 splits, 100 cross-validation folds, five seeds on every fold |
| The network alone | Ten models on the same folds, from "always benign" upwards |
| The weights of the last epoch | Both the last and the best, compared |
| Accuracy at a threshold of 50% | Cancers missed and false alarms at every threshold, run by run |
| A number | A number with an interval |
| No tests | 60 tests, linting, strict typing, CI |

## Limits

- **One group, one method.** 569 samples from one group at one university, documented in 1995 and all measured the same way. The numbers say what is possible on this data, not in a clinic today.
- **569 tumours cannot rank the best models.** The top four are within 0.7 points of each other, and for each of them the interval of the difference to the regression reaches zero. Repeating the cross-validation does not add tumours.
- **The intervals are somewhat too narrow.** They come from redrawing tumours whose predictions are already made. What another sample of patients would do to the training itself is left out.
- **Five seeds are few, and only the network got them.** With other seeds its numbers would move, the threshold numbers of Finding 4 most of all: the medians of the five seeds alone run from 116 to 189 false alarms. The forest and the boosted trees also use random numbers, and were run with one seed.
- **The models are not tuned.** With tuning, single models might move by a few tenths of a percentage point.
- **The network learns from three quarters of each training set**, because its recipe needs the rest for early stopping. Refitted on everything it might gain a little. I kept the recipe of 2020.
- **The thresholds are descriptive.** The threshold that catches 99 cancers in 100 is read off the same predictions it is reported for, and two or three tumours decide where it falls. On new patients it would probably catch fewer.
- **"Sure" is a choice.** Counting an answer above 99% or below 1% as sure is my definition. With 90%, 95% or 99.9% the counts change and the order of the three models does not.
- **The replay is not the original run.** The network of 2020 was not saved and had no seed, so its exact weights are gone. The replay uses the same split, recipe and data, in PyTorch. Finding 2 sets it next to Keras itself.
- **None of this is a medical device**, and nothing here should be used to diagnose anyone.

## References

- Street, Wolberg, Mangasarian. *Nuclear feature extraction for breast tumor diagnosis.* IS&T/SPIE International Symposium on Electronic Imaging: Science and Technology, volume 1905, pages 861-870, 1993.
- Mangasarian, Street, Wolberg. *Breast cancer diagnosis and prognosis via linear programming.* Operations Research 43(4), pages 570-577, 1995.
- Bennett, Mangasarian. *Robust linear programming discrimination of two linearly inseparable sets.* Optimization Methods and Software 1, pages 23-34, 1992.
- Wolberg, Mangasarian, Street, Street. *Breast Cancer Wisconsin (Diagnostic).* UCI Machine Learning Repository, 1993. doi:10.24432/C5DW2B.
