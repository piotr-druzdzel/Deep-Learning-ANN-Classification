# Breast-cancer diagnosis with a neural network: a 2020 project, re-examined

[![CI](https://github.com/piotr-druzdzel/Deep-Learning-ANN-Classification-Cancer-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/Deep-Learning-ANN-Classification-Cancer-Prediction/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-ee4c2c)

In June 2020 I trained a small neural network on the Wisconsin breast-cancer data. It told malignant tumours from benign ones with **97% accuracy** on 114 patients it had not seen.

In 2026 I went back to find out what that number was worth. The 97% holds. Nearly everything around it turned out to be more interesting than the number: the labels were upside down, the result was one draw from a range of 91% to 100%, and a model with 31 parameters scores at least as high as the network with its 1,771.

![Dot plot of the accuracy of nine models in repeated cross-validation. Logistic regression is first with 97.8%, the support-vector machine has 97.6%, the 2020 neural network 97.2%, a single question about one feature 88.9%.](images/models.png)

## In short

- **The labels were upside down.** The course file calls its label column `benign_0__mal_1`. In the data, 0 is malignant and 1 is benign. The notebook trusted the name, so every "malignant" in its report means benign. The accuracy is not affected; the two kinds of mistake swap places.
- **The 97% was one draw.** The same network, on the same 114 test patients, gets between 1 and 5 of them wrong, depending only on the random seed of its training. Over 200 different splits of the patients it scores between 91% and 100%.
- **It did not need a neural network.** A logistic regression with 31 parameters scores 97.8% in cross-validation. The network has 1,771 and scores 97.2%. The regression is ahead in all ten repeats, but by three or four tumours out of 569: too few to call it better, enough to say that the network was not needed. The authors of the data reported 97.5% in 1995, from a single plane through three features.
- **The network is too sure of itself.** Of its 15.9 mistakes per round, it makes 5.9 with more than 99% confidence; the logistic regression, 1.0 of 12.5. To catch 99 cancers in 100, the network has to raise at least twice as many false alarms as the regression, in every one of the ten repeats.
- **Four cancers fool every model.** 498 of the 569 tumours are never misdiagnosed by any of the eight models. Four malignant ones are missed by all eight, every time: on the measurements that separate the classes best, they look like benign tumours.
- **Ten of the thirty features are enough.** The ten "worst" values (for each measurement, the mean of its three largest values in the sample) score 97.7% by themselves. All thirty score 97.8%.
- **The simple model needs fewer patients.** With 160 patients, the regression already scores higher than the network does with 455.

Everything here runs in about three minutes on a laptop, without a GPU, and CI redraws every figure from the committed results.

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

![Two bar charts of the number of test patients diagnosed wrongly out of 114. With the split of 2020 and thirty different training seeds: between 1 and 5. With two hundred different splits: between 0 and 10. The run of 2020, 3 wrong, sits in the middle of both.](images/lottery.png)

- **Same split, 30 different seeds.** The seed sets the starting weights, the order of the batches and the dropout; nothing else changes. Between 1 and 5 of the 114 test patients are diagnosed wrongly: an accuracy between 95.6% and 99.1%. The run of 2020, with 3 wrong, was in the middle.
- **200 different splits of the same patients**, each trained with its own seed. Between 0 and 10 wrong: an accuracy between 91.2% and 100%. In 198 of the 200 splits, at most 7 are wrong (93.9% or more).

A single test on 114 patients cannot say more than that. For 111 right out of 114, the 95% confidence interval runs from 92.5% to 99.1%. For 42 of 43 cancers found, it runs from 88% to 99.6%.

On one split, then, a difference of one percentage point between two models is one patient, and means nothing. The comparisons below use ten-fold cross-validation, repeated ten times, with the same folds for every model.

The replay is written in PyTorch, not in Keras. To see whether that matters, I also ran the notebook's own Keras code 30 times on the split of 2020 ([checks/keras_replay.py](checks/keras_replay.py), with Keras 3.16; the version of 2020 was not recorded). Keras gets between 1 and 5 of the 114 wrong, 3.6 on average, with its best epoch around the 100th. The replay gets between 1 and 5 wrong, 3.4 on average, with its best epoch around the 98th.

## Finding 3: it did not need a neural network

<!-- results:start -->
Ten models, each trained and tested 100 times on the same folds (ten-fold cross-validation, repeated ten times). Means over the ten repeats. The last column is the difference in accuracy to the logistic regression, in percentage points, with the interval that 95% of ten thousand redraws of the 569 tumours fall in.

| Model | Accuracy | Cancers missed, of 212 | False alarms, of 357 | AUC | Against the regression |
|:---|---:|---:|---:|---:|---:|
| Logistic regression | 97.8% | 8.5 | 4.0 | 0.995 |  |
| Support-vector machine | 97.6% | 8.9 | 4.6 | 0.995 | −0.2 (−1.1 to +0.7) |
| **The 2020 network, best weights kept** | 97.2% | 9.0 | 6.7 | 0.988 | −0.6 (−1.4 to +0.2) |
| **The 2020 neural network** | 97.2% | 10.1 | 5.8 | 0.987 | −0.6 (−1.4 to +0.2) |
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

- **The logistic regression is ahead, but not by enough to call it better.** It scores 0.6 of a percentage point more than the 2020 network, and it is ahead in every one of the ten repeats. But 0.6 points are three or four tumours out of 569, and the ten repeats are ten looks at the same tumours. Drawing the 569 tumours again with replacement, ten thousand times, puts the network anywhere from 1.4 points behind the regression to 0.2 points ahead (the last column of the table gives this interval for every model). Tumour by tumour, the network is wrong more often than the regression on 26 tumours and less often on 9. On the 200 splits of Finding 2 the regression is better in 98, the network in 31, and they tie in 71.
- **It gets there with 31 parameters against 1,771.** That is the finding: a far simpler model scores at least as high.
- **No model scores higher.** The support-vector machine comes closest, with 97.6%. The forest and the boosted trees are a point or more behind.
- **None of the models was tuned.** The scikit-learn models run with their default settings (the regression only gets more iterations, so that it converges), and the network is the recipe of 2020. The claim is not that a logistic regression is the best possible model here.
- **The network gets less data for its weights.** As in 2020, it sets a quarter of its training patients aside to decide when to stop. Every other model learns from all of them.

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

![Bar chart of wrong diagnoses among 569 patients. Logistic regression: 12.5, of which 1.0 with more than 99% confidence. The 2020 network with its best weights: 15.7, of which 3.9. The 2020 network as trained in 2020: 15.9, of which 5.9.](images/confidence.png)

- **The network as trained in 2020** is "sure" (above 99% or below 1%) about 90% of its answers. Of its 15.9 wrong diagnoses per round, it is sure about 5.9.
- **With the best weights restored:** 3.9 of 15.7.
- **The logistic regression** is sure about 73% of its answers, and about 1.0 of its 12.5 mistakes.

The threshold is the other thing the notebook did not look at. It noted that the data were "quite balanced", concluded that accuracy "can be a good measure", and used the default threshold of 50%. But a missed cancer and a false alarm do not cost the same.

![Curves of malignant tumours missed against benign tumours called malignant, one for each of the ten repeats and each of two models. At the 50% threshold both models miss 4 to 5% of the cancers. To miss only 1%, the logistic regression flags 11% to 20% of the benign tumours and the 2020 network 25% to 64%.](images/thresholds.png)

Suppose the test has to catch 99 cancers in 100, so that at most 2 of the 212 are missed. In each of the ten repeats I looked for the threshold that does it, and counted the benign tumours it flags.

| | Logistic regression | The 2020 network |
|:---|---:|---:|
| At the threshold of 50%: cancers missed, of 212 | 8.5 | 10.1 |
| At the threshold of 50%: false alarms, of 357 | 4.0 | 5.8 |
| To catch 99 cancers in 100: false alarms, median of the ten repeats | 43 (12%) | 178 (50%) |
| The fewest and the most in a repeat | 39 and 72 | 88 and 229 |
| The threshold it takes | 0.02 to 0.08 | below 0.001 |

- **In every repeat the network needs more false alarms than the regression**, between 2.1 and 5.0 times as many.
- **The spread is wide** because such a threshold is set by the two or three cancers that a model scores lowest.
- **Restoring the best weights does not cure it:** 71 to 196 false alarms, still more than the regression in every repeat. So the hundred extra epochs are not the reason. The network places its hardest cancers below more of the benign tumours than the regression does.

## Finding 5: four cancers fool every model

Eight models are compared here: all but the two baselines. They are of six kinds, since two are logistic regressions and two are the network. They agree on most tumours.

![Scatter plot of all 569 tumours on the two main directions of variation of their 30 measurements. Benign and malignant tumours form two clouds that touch. Most misdiagnosed tumours lie where the clouds meet; the four cancers that all eight models miss lie on the benign side.](images/hard-cases.png)

- **498 of the 569 tumours** are never diagnosed wrongly by any of the eight models, in any of the ten repeats.
- **45** are wrong in most repeats for at least one model; 25 of them are malignant. Most of them trouble only some of the models: 13 are wrong for one model, 14 for two, 9 for three and 5 for four or five.
- **4** are wrong for all eight, in every repeat. All four are cancers that every model calls benign.

On the four measurements that separate the classes best (the worst perimeter, radius, area and concave points), those four look like benign tumours. One sits at the benign median, between the 44th and the 53rd percentile of the benign tumours. The other three lie between the 66th and the 96th. All four are in the lowest sixth of the malignant tumours.

They do stand out elsewhere. One of them lies above 98% of the benign tumours on the standard errors of radius, area and perimeter, and a plane fitted to all 569 tumours puts all four on the right side. But no model finds them when they are held out.

These four cost every model 4 mistakes per round, 0.7 of a percentage point. The rest of a model's mistakes are more its own: of the 11 tumours that the logistic regression usually gets wrong, 7 are usually right for at least one other model.

## Finding 6: ten of the thirty features are enough

The thirty features are ten measurements of the cell nuclei, each summarised three ways: the mean over the nuclei of the sample, its standard error, and the "worst" value, which is the mean of the three largest.

![Heat map of the AUC of each of the thirty features used alone, ten measurements by three summaries. The worst perimeter, radius, area and concave points reach 0.97 to 0.98. The standard errors of texture, smoothness and symmetry are near 0.5.](images/features.png)

- **The "worst" values do the work.** A logistic regression on those ten features scores 97.7%, against 97.8% for all thirty (second table of Finding 3). The ten means score 93.8%, and the ten standard errors 87.6%. For eight of the ten measurements, the "worst" value separates the classes better than the mean or the standard error.
- **One number ranks well and decides poorly.** The worst perimeter alone has an AUC of 0.975. A classifier built on it alone scores 91.7% and misses 31 of the 212 cancers.
- **Much is said three times.** Radius, perimeter and area measure the same thing: the mean radius and the mean perimeter correlate at 0.998. Of the 435 pairs of features, 21 correlate above 0.9.

One reading, which this data cannot test: a sample is suspicious because of its most abnormal cells, not because of its average ones.

## Finding 7: the simple model needs fewer patients

![Line chart of accuracy against the number of patients used for training, from 20 to 455. The logistic regression rises from 92.8% to 97.7% at 160 patients and 97.9% at 455. The 2020 network rises from 84.3% to 97.1%.](images/learning.png)

Each point is the mean of 30 random draws of that many patients, tested on 114 others. The network keeps its best weights here. As in 2020, it sets a quarter of its patients aside to decide when to stop: of 20 patients, it learns from 15.

- **The logistic regression** scores 92.8% with 20 patients and 97.7% with 160.
- **The network** scores 84.3% with 20 patients, 95.8% with 160 and 97.1% with 455.
- **With 160 patients, the regression is ahead of the network with 455.**

The curve stops at 455 patients, where the regression is still gaining a little (97.7%, 97.8% and 97.9% with 160, 320 and 455). It does not say what more patients would bring.

## What I would tell myself in 2020

1. **Check the label against something you know about the world.** Which class is larger? Do tumours with bigger nuclei come out as more malignant? Two minutes would have caught a column name that was wrong.
2. **Read the documentation of the data.** The answer to "does this need a neural network?" was in its documentation, written in 1995.
3. **Try the simplest model first**, and keep it as the bar that everything else has to clear.
4. **Fix every seed, and then vary it on purpose.** One run is an anecdote. Thirty runs are a result.
5. **Put an interval on a difference before calling it one.** Ahead in ten repeats out of ten sounded like a win, until I drew the patients again.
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
make experiments   # all seven experiments                    (3 minutes on a laptop)
make figures       # redraws every figure in images/
make report        # writes the results tables into this README
make ci            # lint, strict types, tests, and the check that README and results agree
```

Or one experiment at a time: `uv run cancer-ann run labels`, `replay`, `lottery`, `compare`, `decisions`, `features` or `learning`.

The comparison with Keras is separate, because TensorFlow is not a dependency of this project: `uv run checks/keras_replay.py` installs it for that one script and takes two minutes.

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
tests/                   54 tests
```

## What changed in the code

| 2020 | 2026 |
|:---|:---|
| One notebook, run top to bottom by hand | A package with a command line; each experiment is one command |
| A course CSV with a misnamed label | The original file, where the diagnosis is a letter |
| Keras, no version recorded | PyTorch and scikit-learn, every dependency locked |
| One split, one run, no seed for the network | 30 seeds, 200 splits, 100 cross-validation folds per model |
| The network alone | Ten models on the same folds, from "always benign" upwards |
| The weights of the last epoch | Both the last and the best, compared |
| Accuracy at a threshold of 50% | Cancers missed and false alarms at every threshold, repeat by repeat |
| No tests | 54 tests, linting, strict typing, CI |

## Limits

- **One group, one method.** 569 samples from one group at one university, documented in 1995 and all measured the same way. The numbers say what is possible on this data, not in a clinic today.
- **569 tumours cannot rank the best models.** The top four are within 0.6 points of each other, and for each of them the interval of the difference to the regression includes zero. Repeating the cross-validation does not add tumours.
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
