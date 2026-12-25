# Breast-cancer diagnosis with a neural network

[![CI](https://github.com/piotr-druzdzel/Deep-Learning-ANN-Classification/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/Deep-Learning-ANN-Classification/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-ee4c2c)

A small neural network that tells malignant breast tumours from benign ones, from 30 measurements of their cell nuclei. The data is the Wisconsin Diagnostic Breast Cancer set: 569 patients, 212 of them with cancer.

The network is the easy part. This project is about what it takes to trust its answer: it is improved in two steps, compared with simple models on the same folds, trained with many seeds and splits, and judged by the kind of mistake it makes and by how sure it is when it is wrong.

![Dot plot of the accuracy of ten models in repeated cross-validation, each with the interval of its difference to the logistic regression. Logistic regression is first with 97.8%; the support-vector machine and five averaged networks have 97.6%; a single network 97.2%; a single question about one feature 88.9%.](images/models.png)

## In short

- **97.6% accuracy** for five averaged networks, on patients they had not seen. A single network scores 97.2%.
- **A logistic regression scores 97.8%.** Between it and the averaged networks lie 0.2 points, well inside the noise of 569 patients. On this data a neural network can be made as good as the simple model, and it is not needed.
- **Two steps made the network better:** keeping the weights of its best epoch, and averaging five networks. Its mistakes made with more than 99% confidence fall from 4.9 per round to 3.1 and then to 1.5.
- **One test set is one draw.** The same network, on the same 114 test patients, gets between 1 and 5 of them wrong, depending only on the random seed of its training. Over 200 different splits it scores between 91% and 100%.
- **Accuracy at a threshold of 50% is not the question.** To catch 99 cancers in 100, the threshold has to come down, and that costs false alarms: 43 of the 357 benign tumours for the regression, 61 for the averaged networks, 129 for a single network.
- **Four cancers fool every model.** 494 of the 569 tumours are never misdiagnosed by any of eight models. Four malignant ones are missed by all eight, every time.
- **Ten of the thirty features are enough**, and with the same patients the regression is ahead of the network at every size from 20 to 455.

Everything here runs in about a minute on a laptop with a dozen cores, without a GPU. Every number on this page is read from `results/`, and a test checks that it still matches.

## Contents

1. [The data](#the-data)
2. [How it works](#how-it-works)
3. [The network, and two steps that improved it](#the-network-and-two-steps-that-improved-it)
4. [Result 1: the network against simple models](#result-1-the-network-against-simple-models)
5. [Result 2: one test set is one draw](#result-2-one-test-set-is-one-draw)
6. [Result 3: which mistake, at which threshold](#result-3-which-mistake-at-which-threshold)
7. [Result 4: how sure it is when it is wrong](#result-4-how-sure-it-is-when-it-is-wrong)
8. [Result 5: four cancers fool every model](#result-5-four-cancers-fool-every-model)
9. [Result 6: ten of the thirty features are enough](#result-6-ten-of-the-thirty-features-are-enough)
10. [Result 7: how many patients it takes](#result-7-how-many-patients-it-takes)
11. [Conclusions](#conclusions)
12. [Run it yourself](#run-it-yourself)
13. [Limits](#limits)
14. [References](#references)
15. [License](#license)

## The data

Wisconsin Diagnostic Breast Cancer (WDBC): 569 breast masses sampled by fine-needle aspiration, 357 benign and 212 malignant. For each, the cell nuclei were measured on a digitised image. The data were created at the University of Wisconsin by William Wolberg, Nick Street and Olvi Mangasarian. Their documentation is dated November 1995.

- **Thirty features:** ten measurements of the nuclei (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension), each summarised three ways: the mean over the nuclei of the sample, its standard error, and the "worst" value, which is the mean of the three largest.
- **The label** is read as a letter, M or B, from the original file. In the code 1 means malignant, the class that must not be missed. Copies of this data that code the diagnosis as 0 and 1 do not agree on which is which, so [a test](tests/test_data.py) checks the labels against something known about the world: the malignant tumours are the ones with the larger nuclei.
- **In this repository:** [data/wdbc.data](data/wdbc.data) and [data/wdbc.names](data/wdbc.names), the two original files as the UCI Machine Learning Repository serves them, unchanged.
- **Licence:** CC BY 4.0, as stated on the [page of the dataset at UCI](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).
- **Citation**, as that page asks for it: Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository. [doi:10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B).
- **"Patients":** the file counts 569 samples, each with its own ID. It does not say that each is a different patient; I write "patients" for readability.

## How it works

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "minNodeWidth": 50, "rankSpacing": 30, "nodeSpacing": 30, "diagramPadding": 10}}}%%
flowchart LR
    data["wdbc.data<br/>569 tumours,<br/>30 features"] --> folds["10-fold cross-<br/>validation,<br/>10 times"]
    folds --> train["Training part<br/>9 folds"]
    folds --> test["Test part<br/>1 fold, never<br/>trained on"]
    train --> nets["Neural network<br/>average of 5<br/>training seeds"]
    train --> simple["Simple models<br/>logistic regression,<br/>SVM, trees, neighbours"]
    nets --> scores["Predictions for<br/>the test part"]
    simple --> scores
    test --> scores
    scores --> results["results/, figures<br/>and tables<br/>of this page"]
    results ~~~ pad["...................."]:::pad
    classDef pad fill:none,stroke:none,color:transparent
```

Every model is trained on nine tenths of the patients and asked about the tenth it has not seen; this is repeated until every patient has been asked about ten times. All models get the same folds, so they can be compared patient by patient. Scaling is fitted on the training part only.

## The network, and two steps that improved it

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "minNodeWidth": 50, "rankSpacing": 30, "nodeSpacing": 30, "diagramPadding": 10}}}%%
flowchart LR
    features["30 features<br/>scaled to 0..1"] --> hidden1["Dense 30<br/>ReLU, dropout 25%"]
    hidden1 --> hidden2["Dense 20<br/>ReLU, dropout 25%"]
    hidden2 --> hidden3["Dense 10<br/>ReLU, dropout 25%"]
    hidden3 --> output["Dense 1<br/>sigmoid"]
    output --> answer["Probability<br/>of malignant"]
    answer ~~~ pad["...................."]:::pad
    classDef pad fill:none,stroke:none,color:transparent
```

- **Size:** 1,771 parameters.
- **Training:** Adam, batches of 64, binary cross-entropy. A quarter of the training patients is set aside, and training stops when the loss on them has not improved for 100 epochs.
- **Written in PyTorch**, with the initialisation and optimiser settings of Keras, in which the first version of this project was written in 2020.

![Line chart of training and validation loss over 192 epochs. The validation loss is lowest at epoch 92; training runs on until epoch 192, where the training loss has fallen further and the validation loss has risen.](images/training.png)

**Step 1: keep the weights of the best epoch.** Early stopping notices that the network has stopped improving only 100 epochs later. Keras' `EarlyStopping` then returns the weights of that last epoch, unless `restore_best_weights=True` is set. Over 30 trainings the best epoch is the 98th on average, and training stops at the 198th. The accuracy hardly notices. What the extra epochs change is how sure the network is of itself.

**Step 2: average five networks.** Trained with five different seeds, five networks disagree on a few patients. The mean of their answers is steadier than any one of them.

| | Accuracy | Wrong and more than 99% sure, per round | False alarms needed to catch 99 cancers in 100 |
|:---|---:|---:|---:|
| One network, weights of the last epoch | 97.1% | 4.9 | 168 |
| One network, best weights kept | 97.2% | 3.1 | 129 |
| Five networks, averaged | 97.6% | 1.5 | 61 |
| Logistic regression, for comparison | 97.8% | 1.0 | 43 |

A round is one run of the cross-validation: every tumour diagnosed once, by a model that had not seen it. The last column is a median over those runs, out of 357 benign tumours. Results 3 and 4 show where these numbers come from, and how far to trust them.

## Result 1: the network against simple models

<!-- results:start -->
Every model is trained and tested 100 times on the same folds (ten-fold cross-validation, repeated ten times). The network is trained five times on every fold, with five seeds: the two single-network rows are means over all of them, and the averaged row is the mean of the five networks' answers. The last column is the difference in accuracy to the logistic regression, in percentage points, with the interval that 95% of ten thousand redraws of the 569 tumours fall in.

| Model | Accuracy | Cancers missed, of 212 | False alarms, of 357 | AUC | Against the regression |
|:---|---:|---:|---:|---:|---:|
| Logistic regression | 97.8% | 8.5 | 4.0 | 0.995 |  |
| Support-vector machine | 97.6% | 8.9 | 4.6 | 0.995 | −0.2 (−1.1 to +0.7) |
| **Five neural networks, averaged** | 97.6% | 8.2 | 5.7 | 0.993 | −0.2 (−1.0 to +0.5) |
| **Neural network, best weights kept** | 97.2% | 9.9 | 6.2 | 0.988 | −0.6 (−1.3 to 0.0) |
| **Neural network, weights of the last epoch** | 97.1% | 9.8 | 6.5 | 0.987 | −0.7 (−1.4 to 0.0) |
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

- **Five averaged networks and a logistic regression are level.** The regression scores 0.2 of a percentage point more. Drawing the 569 tumours again with replacement, ten thousand times, puts the averaged networks between 1.0 points behind it and 0.5 ahead (95% interval; the last column of the table gives it for every model).
- **A single network is 0.6 points behind the regression**, with each of the five seeds (0.5 to 0.9 points) and in 46 of its 50 runs. Its interval reaches zero only just.
- **The regression has 31 parameters, a network 1,771.** No model scores higher than the simplest one that looks at all the features.
- **None of the models was tuned.** The scikit-learn models run with their default settings, and the network with the one recipe above. The claim is not that a logistic regression is the best possible model here.
- **The network gets less data for its weights.** It sets a quarter of its training patients aside to decide when to stop; which quarter is one more thing the seed decides. Every other model learns from all of them.

The authors of the data came to the same place in 1995. Their documentation lists these results:

> - sets are linearly separable using all 30 input features
> - best predictive accuracy obtained using one separating plane in the 3-D space of Worst Area, Worst Smoothness and Mean Texture. Estimated accuracy 97.5% using repeated 10-fold crossvalidations. Classifier has correctly diagnosed 176 consecutive new patients as of November 1995.

- **The first statement checks out here.** A logistic regression with next to no regularisation separates all 569 tumours without a mistake.
- **The second I can only approach.** The authors found their three features by an exhaustive search and placed the plane with a linear program. A plain logistic regression on the same three features scores 96.5% in my cross-validation.
- **The third is the one to envy.** 176 new patients in a row are a test that no cross-validation replaces.

## Result 2: one test set is one draw

The usual way to test a model is one split: train on most patients, test on the rest, report one number. Here is how much that number moves when nothing changes but chance.

![Two bar charts of the number of test patients diagnosed wrongly out of 114. On one split, with thirty different training seeds: between 1 and 5. With two hundred different splits: between 0 and 10.](images/stability.png)

- **One split, 30 different seeds.** 60% of the patients for training, 20% to decide when to stop, 20% for the test. The seed sets the starting weights, the order of the batches and the dropout; nothing else changes. Between 1 and 5 of the 114 test patients are diagnosed wrongly: an accuracy between 95.6% and 99.1%.
- **200 different splits of the same patients**, each trained with its own seed. Between 0 and 10 wrong: an accuracy between 91.2% and 100%. In 198 of the 200 splits, at most 7 are wrong (93.9% or more).

A single test on 114 patients cannot say more than that. Even a good result is loose: 111 right out of 114 has a 95% confidence interval from 92.5% to 99.1%.

On one split, then, a difference of one percentage point between two models is one patient, and means nothing. That is why every comparison on this page uses ten-fold cross-validation, repeated ten times, with the same folds for every model and five seeds for the network.

## Result 3: which mistake, at which threshold

A missed cancer and a false alarm do not cost the same, so accuracy at a threshold of 50% answers a question nobody asked. Suppose the test has to catch 99 cancers in 100, so that at most 2 of the 212 are missed. In each run I looked for the threshold that does it, and counted the benign tumours it flags.

![Two panels. Above, the share of benign tumours that has to be flagged so that no more than a given share of the cancers is missed: the median run of the logistic regression, of five averaged networks and of a single network, each with a band for the middle half of its runs. Below, the share flagged at the threshold that still catches 99 of 100 cancers, one mark per run: median 12% for the logistic regression, 17% for five averaged networks and 36% for a single network, whose runs spread from 8% to 94%.](images/thresholds.png)

| | Logistic regression | Five networks, averaged | One network |
|:---|---:|---:|---:|
| At the threshold of 50%: cancers missed, of 212 | 8.5 | 8.2 | 9.9 |
| At the threshold of 50%: false alarms, of 357 | 4.0 | 5.7 | 6.2 |
| To catch 99 cancers in 100: false alarms, median of the runs | 43 (12%) | 61 (17%) | 129 (36%) |
| The fewest and the most in a run | 39 and 72 | 39 and 93 | 30 and 335 |

- **Caution is expensive for a single network.** Its median is three times the regression's, and its runs spread widely: such a threshold is set by the two or three cancers that a model scores lowest.
- **Averaging five networks halves the cost**, from 129 false alarms to 61.
- **The averaged networks and the regression cannot be told apart here.** When the tumours are drawn again, the ratio of their medians runs from 0.6 to 2.8 (95% interval).
- **At 50% the averaged networks miss the fewest cancers**, 8.2 of 212, and pay for it with more false alarms than the regression.

## Result 4: how sure it is when it is wrong

![Bar chart of wrong diagnoses among 569 patients per round. Logistic regression: 12.5, of which 1.0 with more than 99% confidence. Five averaged networks: 13.9, of which 1.5. One network with its best weights: 16.1, of which 3.1. One network with the weights of its last epoch: 16.3, of which 4.9.](images/confidence.png)

A model that is wrong should at least not be certain. Here an answer counts as "sure" when the probability is above 99% or below 1%.

- **A single network with the weights of its last epoch** is sure about 88% of its answers. Of its 16.3 wrong diagnoses per round, it is sure about 4.9 (4.3 to 5.9, depending on the seed).
- **With the best weights kept:** 3.1 of 16.1.
- **Five networks, averaged:** 1.5 of 13.9.
- **The logistic regression** is sure about 73% of its answers, and about 1.0 of its 12.5 mistakes.

A single network with its last weights makes 3.9 more confident mistakes per round than the regression; when the tumours are drawn again, that number stays between 1.2 and 7.3 (95% interval). For the averaged networks the difference is 0.5, and its interval starts at zero.

## Result 5: four cancers fool every model

Eight models are compared here: all but the two baselines and the average. They are of six kinds, since two are logistic regressions and two are the network. They agree on most tumours.

![Scatter plot of all 569 tumours on the two main directions of variation of their 30 measurements, benign ones as dots and malignant ones as triangles. The two groups form clouds that touch. Most misdiagnosed tumours lie where the clouds meet; the four cancers that all eight models miss lie on the benign side.](images/hard-cases.png)

- **494 of the 569 tumours** are never diagnosed wrongly by any of the eight models, in any run.
- **44** are wrong most of the time for at least one model; 24 of them are malignant. Most of them trouble only some of the models: 13 are wrong for one model, 12 for two, 9 for three and 6 for four to six.
- **4** are wrong for all eight, every time. All four are cancers that every model calls benign.

The four measurements that separate the classes best are the worst perimeter, radius, area and concave points. The first three all measure the size of the largest nuclei. On these four, two of the cancers look like ordinary benign tumours: one sits at the benign median (44th to 53rd percentile of the benign tumours), the other between the 66th and the 73rd. The other two lie where the classes overlap, between the 86th and the 96th percentile of the benign. All four are in the lowest sixth of the malignant tumours.

One of the four does stand out elsewhere: it lies above 98% of the benign tumours on the standard errors of radius, area and perimeter. And a plane fitted to all 569 tumours puts all four on the right side, but that plane has seen their labels. Held out, none of the eight models finds them.

These four cost every model 4 mistakes per round, 0.7 of a percentage point. The rest of a model's mistakes are more its own: of the 11 tumours that the logistic regression usually gets wrong, 7 are usually right for at least one other model.

## Result 6: ten of the thirty features are enough

![Heat map of the AUC of each of the thirty features used alone, ten measurements by three summaries. The worst perimeter, radius, area and concave points reach 0.97 to 0.98. The standard errors of texture, smoothness and symmetry are near 0.5.](images/features.png)

- **The "worst" values do the work.** A logistic regression on those ten features scores 97.7%, against 97.8% for all thirty (second table of Result 1). The ten means score 93.8%, and the ten standard errors 87.6%. For eight of the ten measurements, the "worst" value separates the classes better than the mean or the standard error.
- **One number ranks well and decides poorly.** The worst perimeter alone has an AUC of 0.975. A classifier built on it alone scores 91.7% and misses 31 of the 212 cancers.
- **Much is said three times.** Radius, perimeter and area measure the same thing: the mean radius and the mean perimeter correlate at 0.998. Of the 435 pairs of features, 21 correlate above 0.9.

One reading, which this data cannot test: a sample is suspicious because of its most abnormal cells, not because of its average ones.

## Result 7: how many patients it takes

![Line chart of accuracy against the number of patients used for training, from 20 to 455, with narrow bands around both lines. The logistic regression rises from 93.1% to 97.7%. A single neural network rises from 86.0% to 96.9% and stays below the regression at every size.](images/learning.png)

Each point is the mean of 200 random draws. In every draw, 114 patients are held out for the test, and the training sets are taken from the other 455, each one a part of the next larger. Both models learn from the same patients. The network is a single one with its best weights, and it sets a quarter of its patients aside to decide when to stop: of 20 patients, it learns from 15.

| Patients | Logistic regression | One neural network | The regression is ahead by |
|---:|---:|---:|---:|
| 20 | 93.1% | 86.0% | 7.1 points (5.9 to 8.3) |
| 40 | 94.8% | 90.8% | 4.0 points (3.5 to 4.5) |
| 80 | 96.2% | 93.5% | 2.7 points (2.3 to 3.1) |
| 160 | 96.9% | 95.3% | 1.6 points (1.3 to 1.9) |
| 320 | 97.4% | 96.6% | 0.9 points (0.7 to 1.0) |
| 455 | 97.7% | 96.9% | 0.8 points (0.6 to 1.0) |

- **The regression is ahead at every size.** None of the six intervals includes zero.
- **It does better with half the patients.** With 20 patients it scores 2.2 points more than the network does with 40; with 40, 1.3 more than the network with 80; with 80, 0.9 more than the network with 160; with 160, 0.4 more than the network with 320.
- **With 160 patients it is where the network is with all 455:** 96.9%.

The intervals say how well 200 draws pin down their own mean. All the draws share the same 569 patients, and the curve stops at 455, so it does not say what more patients would bring.

## Conclusions

1. **Try the simplest model first**, and keep it as the bar that everything else has to clear. Here a logistic regression with 31 parameters is that bar, and nothing clears it.
2. **A network can be made as good, with care.** Keeping the best weights and averaging five networks bring it level with the regression, at five times 1,771 parameters.
3. **One run is an anecdote.** Fix every seed, and then vary it on purpose: the same network gets 1 to 5 of 114 patients wrong.
4. **Put an interval on a difference before calling it one.** With 569 patients, half a percentage point is not a result.
5. **Ask which mistake matters**, and choose the threshold for it. The cost of catching 99 cancers in 100 separates the models far more than their accuracy does.
6. **Know what a library does by default.** Early stopping without restoring the best weights returns a network that is surer of itself than it should be.
7. **Look at the mistakes, not only at their number.** That four cancers fool every model says more about the problem than the second decimal of any score.
8. **Check the label against something you know about the world**, not against a column name.

## Run it yourself

You need [uv](https://docs.astral.sh/uv/). No GPU, and no download: the data is in the repository.

```bash
uv sync --locked
make experiments   # all six experiments       (a minute on a laptop with a dozen cores)
make figures       # redraws every figure in images/
make report        # writes the results tables into this README
make ci            # lint, strict types, tests, and the check that README and results agree
```

Or one experiment at a time: `uv run cancer-ann run seeds`, `splits`, `compare`, `decisions`, `features` or `learning`.

The numbers in the prose are tested: [tests/test_readme.py](tests/test_readme.py) reads them out of `results/` again. If you run the experiments on another machine and a number moves in its last digit, `make ci` tells you which sentence to update.

### Layout

```
data/                    the original UCI files
src/cancer_ann/
  data.py                reading the original file
  network.py             the network in PyTorch, and its training
  models.py              the models of the comparison
  evaluate.py            scores, intervals, repeated cross-validation on shared folds
  experiments.py         the six experiments
  figures.py             every figure of this page
  report.py              the results tables of this page
results/                 every number, as JSON; every prediction and curve, as CSV
images/                  the figures
tests/                   56 tests
```

## Limits

- **One group, one method.** 569 samples from one group at one university, documented in 1995 and all measured the same way. The numbers say what is possible on this data, not in a clinic today.
- **569 tumours cannot rank the best models.** The top four are within 0.6 points of each other, and for each of them the interval of the difference to the regression reaches zero. Repeating the cross-validation does not add tumours.
- **The intervals are somewhat too narrow.** They come from redrawing tumours whose predictions are already made. What another sample of patients would do to the training itself is left out.
- **Five seeds are few, and only the network got them.** With other seeds its numbers would move, the threshold numbers of Result 3 most of all: the medians of the five seeds alone run from 73 to 157 false alarms for a single network. The forest and the boosted trees also use random numbers, and were run with one seed.
- **The models are not tuned.** With tuning, single models might move by a few tenths of a percentage point.
- **The network learns from three quarters of each training set**, because it needs the rest for early stopping. Refitted on everything it might gain a little.
- **The thresholds are descriptive.** The threshold that catches 99 cancers in 100 is read off the same predictions it is reported for, and two or three tumours decide where it falls. On new patients it would probably catch fewer.
- **"Sure" is a choice.** Counting an answer above 99% or below 1% as sure is my definition. With 90%, 95% or 99.9% the counts change, and the single networks stay well above the regression.
- **None of this is a medical device**, and nothing here should be used to diagnose anyone.

## References

- Street, Wolberg, Mangasarian. *Nuclear feature extraction for breast tumor diagnosis.* IS&T/SPIE International Symposium on Electronic Imaging: Science and Technology, volume 1905, pages 861-870, 1993.
- Mangasarian, Street, Wolberg. *Breast cancer diagnosis and prognosis via linear programming.* Operations Research 43(4), pages 570-577, 1995.
- Bennett, Mangasarian. *Robust linear programming discrimination of two linearly inseparable sets.* Optimization Methods and Software 1, pages 23-34, 1992.
- Wolberg, Mangasarian, Street, Street. *Breast Cancer Wisconsin (Diagnostic).* UCI Machine Learning Repository, 1993. doi:10.24432/C5DW2B.

## License

The code is available under the MIT licence, see [`LICENSE`](LICENSE). The data files in [`data/`](data) are not covered by it: the UCI Machine Learning Repository publishes them under CC BY 4.0, see [The data](#the-data).
