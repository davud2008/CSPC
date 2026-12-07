
# PW4 — Machine Learning: Supervised and Unsupervised Learning

## How to reproduce everything

```bash
conda activate cspc
cd PW4
snakemake --cores 1
```

This one command downloads the concrete data, runs Session A and Session B, and writes every table and figure into `results/`.

**Data sources**

- I.-C. Yeh, "Modeling of strength of high-performance concrete using artificial neural networks", *Cement and Concrete Research* 28(12), 1797–1808 (1998). UCI Machine Learning Repository, Concrete Compressive Strength dataset (id 165).
- M. Forina et al., *PARVUS — An Extendible Package for Data Exploration, Classification and Correlation*, Institute of Pharmaceutical and Food Analysis and Technologies, Genoa, Italy (1988). UCI Machine Learning Repository, Wine dataset (shipped with scikit-learn as `load_wine`).

# SESSION A — Concrete Strength

## A1 — Load the Data

The Concrete Compressive Strength dataset (Yeh, 1998) was downloaded from the UCI Machine Learning Repository with `fetch_ucirepo(id=165)` in `fetch_concrete.py`. The script prints `concrete.metadata` and `concrete.variables`; the new short names were checked against the order of the variables table (Cement, Blast Furnace Slag, Fly Ash, Water, Superplasticizer, Coarse Aggregate, Fine Aggregate, Age) and match it.

The dataset contains 1030 laboratory experiments, 8 input features and 1 target variable.

### Variables and Units

| Variable | Description | Unit |
|---|---|---|
| cement | Cement quantity | kg/m³ |
| slag | Blast furnace slag | kg/m³ |
| ash | Fly ash | kg/m³ |
| water | Water quantity | kg/m³ |
| superplastic | Superplasticizer quantity | kg/m³ |
| coarse_agg | Coarse aggregate | kg/m³ |
| fine_agg | Fine aggregate | kg/m³ |
| age | Concrete age | days |
| strength | Compressive strength | MPa |

The input variables are stored in X, while the target variable is stored in y.

The dataset was saved as `data/concrete.csv` for further analysis.

## A2 — Clean and Look

The dataset was checked for duplicate rows and missing values.

### Cleaning Results

| Measurement | Result |
|---|---:|
| Original rows | 1030 |
| Duplicate rows | 25 |
| Missing values | 0 |
| Cleaned rows | 1005 |

All duplicate rows were removed using `drop_duplicates()`.

Duplicate rows can cause data leakage if identical observations appear in both training and testing sets. This can lead to an unrealistically high evaluation score.

No missing values were found.

### Data Analysis

The `describe()` function was used to examine the statistical properties of the dataset.

The inputs are on very different numerical scales. Coarse aggregate (≈ 800–1150 kg/m³), fine aggregate (≈ 590–990 kg/m³), cement (≈ 100–540 kg/m³) and water (≈ 120–250 kg/m³) are in the hundreds, while superplasticizer is only 0–32 kg/m³ and age is 1–365 days. Any method based on distances (KNN) or on comparing coefficients needs scaling because of this (see A6 and A8).

### Strength vs Cement

The scatter plot shows a generally positive relationship between cement quantity and concrete strength.

Increasing cement content tends to increase compressive strength, although other ingredients also influence the result.

### Strength vs Age

The scatter plot shows that concrete strength generally increases with curing age.

However, the relationship is not perfectly linear.

## A3 — Train/Test Split

The cleaned dataset was divided into training and testing sets using `train_test_split()`.

Parameters:
- test_size = 0.2
- random_state = 42
- shuffle = True

### Split Results

| Dataset | Rows |
|---|---:|
| Training data | 804 |
| Testing data | 201 |

The training set contains 80% of the observations, while the testing set contains 20%.

The training data is used to fit the models, while the testing data is used to evaluate their performance.

## A4 — Linear Regression

A Linear Regression model was trained using the 8 input features.

The model learns a linear relationship between the concrete ingredients, age and compressive strength.

### Fitted Equation

The fitted regression equation is:

```text
strength = -23.3893
+ 0.1167 × cement
+ 0.0981 × slag
+ 0.0846 × ash
- 0.1314 × water
+ 0.3315 × superplastic
+ 0.0155 × coarse_agg
+ 0.0206 × fine_agg
+ 0.1106 × age
```

Units: strength and the intercept are in MPa; the coefficient of every ingredient is in MPa per kg/m³; the coefficient of age is in MPa per day.

The coefficients represent the change in predicted strength for a one-unit increase in each feature, keeping the other features constant.

### Evaluation Results

| Metric | Value |
|---|---:|
| Train RMSE | 10.0018 |
| Test RMSE | 11.1913 |
| Test MAE | 8.8953 |
| Train R² | 0.6099 |
| Train Adjusted R² | 0.6059 |
| Test R² | 0.5802 |

### Residuals vs Age

Plot: `results/residuals_age.png` (test set, residual = true − predicted strength, log x-axis)

The residuals are not random noise around zero, and they make an arch:

- young concrete (1–7 days): residuals mostly **negative** (−5 to −27 MPa), so the model over-predicts strength;
- 14–100 days: residuals mostly **positive** (up to +36 MPa), so the model under-predicts;
- very old concrete (≈ 365 days): negative again.

The model assumes that strength grows linearly with age (+0.11 MPa per day forever). Real concrete gains strength fast at first and then levels off, roughly like log(age). A systematic pattern in the residuals means the model is **missing a structure** (here the shape of the age effect is wrong), not just that the data are noisy. The fix is a better form of the model (polynomial terms in A5, or log(age) in the Bonus).

### Conclusion

The Linear Regression model explains approximately 58% of the variance in concrete strength on the testing dataset.

The test RMSE is slightly higher than the training RMSE, indicating that the model performs somewhat worse on unseen data.

The model provides a useful baseline, but it cannot fully capture nonlinear relationships.

## A5 — Polynomial Regression

Polynomial Regression was used to capture nonlinear relationships between the input features and concrete strength.

PolynomialFeatures was tested with degrees 1, 2, 3 and 4.

StandardScaler was applied to standardize the expanded features.

### Results

| Degree | Features | Train RMSE | Test RMSE | Train R² | Train Adjusted R² | Test R² |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 10.0018 | 11.1913 | 0.6099 | 0.6059 | 0.5802 |
| 2 | 44 | 6.9892 | 8.3080 | 0.8095 | 0.7984 | 0.7686 |
| 3 | 164 | 4.3961 | 5.9515 | 0.9246 | 0.9053 | 0.8813 |
| 4 | 494 | 2.3339 | 39.4096 | 0.9788 | 0.9448 | -4.2061 |

### Discussion

Degree 1 represents ordinary Linear Regression.

Degree 2 improves the model performance by introducing quadratic terms and interactions.

Degree 3 achieves the best testing performance, with a test R² of approximately 0.8813.

Degree 4 produces a very low training error but a very high testing error. This indicates severe overfitting.

The number of features increases significantly with polynomial degree. At degree 4, there are 494 features compared with 804 training observations.

Adjusted R² alone does not protect against overfitting.

### Final Choice

Degree 3 was selected because it provides the best balance between model complexity and predictive performance.

It achieves the lowest test RMSE and the highest test R² among the tested polynomial models.

## A6 — Classification: KNN and Decision Tree

The regression target was turned into a binary class:

- class 1 (strong): strength ≥ 40 MPa
- class 0 (weak): strength < 40 MPa

### Class Distribution

| Class | Share |
|---|---:|
| 0 (weak) | 64.2% |
| 1 (strong) | 35.8% |

The classes are imbalanced, so the split was made with `stratify=y_class` (test_size = 0.2, random_state = 42). Both sets keep the same proportions:

| Dataset | Rows | Class 0 | Class 1 |
|---|---:|---:|---:|
| Training | 804 | 516 | 288 |
| Testing | 201 | 129 | 72 |

A model that always predicts "weak" would already reach about 64% accuracy, so this is the baseline to beat.

### KNN — Accuracy vs K

KNN was used inside a pipeline with `StandardScaler`.

| K | Train Accuracy | Test Accuracy |
|---:|---:|---:|
| 1 | 0.9975 | 0.8308 |
| 3 | 0.9341 | 0.8010 |
| 5 | 0.9067 | 0.8159 |
| 7 | 0.8930 | 0.8358 |
| 15 | 0.8483 | 0.8259 |
| 25 | 0.8408 | 0.8060 |
| 51 | 0.8047 | 0.7811 |
| 101 | 0.7575 | 0.7363 |

Plot: `results/A6_knn_accuracy.png`

- Small K (K = 1) memorises the training set (train accuracy ≈ 1.0): overfitting.
- Large K (K = 101) averages over too many neighbours, and both accuracies drop: underfitting.
- K = 7 gives the best test accuracy (0.8358) with a moderate train–test gap (0.89 vs 0.84), so it was chosen. K = 1 has almost the same test accuracy (0.8308), but its train accuracy of 1.0 shows that it just memorises; K = 7 is a smoother, safer choice.

### Effect of Scaling

| KNN (K = 7) | Test Accuracy |
|---|---:|
| With StandardScaler | 0.8358 |
| Without scaling | 0.8209 |

KNN is based on distances. Without scaling, features with large values (coarse and fine aggregate, cement) dominate the distance, and small-scale features such as superplasticizer have almost no effect. Scaling gives every feature the same weight.

### Stability Across Splits

KNN (K = 7) was evaluated on five different random splits:

| random_state | Test Accuracy |
|---:|---:|
| 0 | 0.8010 |
| 1 | 0.8507 |
| 2 | 0.8209 |
| 3 | 0.8358 |
| 4 | 0.8060 |

The accuracy changes by about 5 percentage points (0.80–0.85) depending only on which rows end up in the test set. A single split is therefore not a precise measure: differences of 1–2 points between models should not be over-interpreted.

Using this spread:
- K = 1, 5, 7, 15 (0.82–0.84) cannot really be told apart; only K ≥ 51 is clearly worse.
- The scaling effect (0.836 vs 0.821, 1.5 points) is smaller than the spread, so on this split alone it is not a strong proof. The main reason for scaling is the argument about distances above.
- KNN (0.836) and the depth-5 tree (0.846) are equally good within the noise.

### Decision Tree — Accuracy vs Depth

The tree used `criterion="entropy"`, `min_samples_leaf=1` and `random_state=0`.

| Max Depth | Leaves | Train Accuracy | Test Accuracy |
|---|---:|---:|---:|
| 1 | 2 | 0.7550 | 0.7015 |
| 2 | 4 | 0.7550 | 0.7015 |
| 3 | 8 | 0.8396 | 0.7960 |
| 4 | 16 | 0.8694 | 0.8259 |
| 5 | 26 | 0.8893 | 0.8458 |
| 6 | 38 | 0.9303 | 0.8408 |
| 8 | 61 | 0.9726 | 0.8557 |
| None | 80 | 0.9975 | 0.8806 |

Plot: `results/A6_tree_accuracy.png`

The gap between train and test accuracy grows with depth: ≈ 0.04–0.05 for depth ≤ 5, 0.09 at depth 6, 0.12 at depth 8 and 0.12 for the unlimited tree. As depth grows, training accuracy rises to almost 100% and the number of leaves grows quickly. The unlimited tree has the highest test accuracy on this split, but with 80 leaves for 804 rows it fits the training data almost perfectly, and given the split-to-split variation shown above, this small gain is not reliable.

Depth 5 (26 leaves) was chosen as a compromise: good test accuracy (0.8458), a small gap between train and test, and a tree that is still readable.

- **Gained** compared with the unlimited tree: a model a person can read and check (26 rules instead of 80), less overfitting, more stable predictions.
- **Lost**: about 3 points of test accuracy on this split (0.846 vs 0.881), which is about the size of the split-to-split noise.

### Top Two Levels of the Tree

```text
|--- age <= 42.00
|   |--- cement <= 257.70
|   |--- cement >  257.70
|--- age >  42.00
|   |--- superplastic <= 6.45
|   |--- superplastic >  6.45
```

**Root question: "Is the age ≤ 42 days?"** The first split is on age: young concrete (≤ 42 days) is usually weak. For young concrete, cement content decides next; for older concrete, superplasticizer does. This agrees with the physics: strength grows with curing time and with cement content, and superplasticizer allows less water.

## A7 — The Metrics That Matter

### Classification Metrics

Two classification models were evaluated: KNN and Decision Tree.

The following metrics were calculated using the test dataset.

| Model | TP | FP | FN | TN | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KNN | 54 | 15 | 18 | 114 | 0.8358 | 0.7826 | 0.7500 | 0.7660 |
| Decision Tree | 58 | 17 | 14 | 112 | 0.8458 | 0.7733 | 0.8056 | 0.7891 |

### Threshold Comparison

Different classification thresholds were tested using the KNN model.

| Threshold | TN | FP | FN | TP | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| 0.3 | 106 | 23 | 11 | 61 | 0.7262 | 0.8472 |
| 0.5 | 114 | 15 | 18 | 54 | 0.7826 | 0.7500 |
| 0.7 | 118 | 11 | 33 | 39 | 0.7800 | 0.5417 |
| 0.9 | 128 | 1 | 54 | 18 | 0.9474 | 0.2500 |

### Discussion

In construction, a False Positive (FP) is particularly dangerous because weak concrete may be incorrectly classified as sufficiently strong.

Precision is important because it measures how many samples predicted as strong actually belong to the strong class.

Increasing the classification threshold reduces False Positives and increases precision, but it also reduces recall.

### Final Choice

A threshold of 0.9 was selected to prioritize safety.

At this threshold, precision reaches approximately 94.74%, with only one False Positive.

However, recall decreases to 25%, meaning that many samples that actually meet the strength requirement are classified as weak.

This demonstrates the trade-off between safety and classification performance.

## A8 — Feature Importance

Five views of importance were computed (`results/A8_feature_importance.csv`):

| Feature | Raw coef (MPa per unit) | Standardised coef (MPa per 1 SD) | Tree importance | KNN permutation (ΔF1) | Tree permutation (ΔF1) |
|---|---:|---:|---:|---:|---:|
| cement | 0.1167 | 12.12 | 0.253 | 0.165 | 0.170 |
| slag | 0.0981 | 8.44 | 0.036 | 0.055 | 0.009 |
| ash | 0.0846 | 5.44 | 0.037 | 0.016 | 0.000 |
| water | −0.1314 | −2.83 | 0.095 | 0.068 | 0.012 |
| superplastic | 0.3315 | 1.97 | 0.164 | 0.066 | 0.188 |
| coarse_agg | 0.0155 | 1.20 | 0.011 | 0.038 | 0.002 |
| fine_agg | 0.0206 | 1.67 | 0.091 | 0.081 | 0.072 |
| age | 0.1106 | 6.89 | 0.313 | 0.176 | 0.165 |

Bar charts: `A8_standardized_importance.png`, `A8_tree_importance.png`, `A8_knn_importance.png`, `A8_tree_permutation.png`.

### Raw vs standardised coefficients

- Ranking by |raw coefficient|: superplastic > water > cement > age > slag > ash > fine_agg > coarse_agg.
- Ranking by |standardised coefficient|: cement > slag > age > ash > water > superplastic > fine_agg > coarse_agg.

The raw coefficient is "MPa per kg/m³" (or per day), so it depends on the unit and on how much the input varies. Superplasticizer has the largest raw coefficient only because it is used in very small amounts (0–32 kg/m³): one extra kg/m³ is a big change for it, but a tiny change for cement or aggregate. The standardised coefficient measures the effect of a typical change (one standard deviation) of each input, so inputs become comparable. After standardising, superplasticizer falls from 1st to 6th, and cement, slag and age move to the top.

### Do the methods agree?

Yes, on the top two: **cement and age** are in the top three of every scaled method (standardised coefficient, tree importance, both permutation importances). The third place depends on the model: slag for the linear model, superplasticizer for the tree, fine aggregate for KNN. Coarse aggregate is near the bottom everywhere.

### Consistency with engineering knowledge

Engineers say strength is controlled by the water-to-cement ratio and by curing age. Age and cement are indeed at the top. Water alone ranks only in the middle, but this is expected: what matters physically is the *ratio* water/cement, and a linear model with separate columns can only see it through cement (large positive) and water (negative). Superplasticizer is also important in the tree, and its role is to reduce the water needed, so it is part of the same water/cement story. The ranking is therefore consistent with the physics (see also the Bonus, where using w/b directly helps).

### Importance is not causation

No. A high importance only says that the model **uses** this input to predict, i.e. the input is associated with strength in this dataset. As in PW3 (correlation ≠ causation), inputs are correlated with each other (e.g. mixes with a lot of superplasticizer also tend to have less water and more cement), so the importance can belong partly to another ingredient. Only a controlled experiment, changing one ingredient while keeping the others fixed, can show that changing it changes the strength.

## BONUS — Let Physics Choose the Features

### Model 1 — Logarithmic Age

Cement hydration slows down with time, so the age feature was replaced with `np.log(age)` and a plain Linear Regression was trained.

### Model 2 — Water-to-Binder Ratio

Starting from the log-age dataset, the water feature was replaced with the water-to-binder ratio (Abrams' law):

`w/b = water / (cement + slag + ash)`

### Results

| Model | Features p | Test R² |
|---|---:|---:|
| Linear regression (raw) | 8 | 0.5802 |
| Polynomial degree 2 | 44 | 0.7686 |
| Linear, log(age) | 8 | 0.8037 |
| Linear, log(age) + w/b | 8 | 0.8064 |
| Polynomial degree 3 | 164 | 0.8813 |

### Discussion

One physically motivated change, log(age), raises the test R² from 0.58 to 0.80 **without adding any feature**. With only 8 features it beats the degree-2 polynomial, which needs 44 features. Replacing water by w/b adds a little more (+0.003). The degree-3 polynomial is still better (0.88), but it needs 164 features, cannot be interpreted, and is close to the overfitting seen at degree 4.

Domain knowledge gives a large part of the gain for almost no cost in complexity, and the model stays readable. Model flexibility can find the remaining structure, but it pays with many parameters and a risk of overfitting. The best approach combines both: use physics to choose good features, then add flexibility only where it is needed.

---

# SESSION B — Wine Chemistry (Unsupervised Learning)

## B1 — Load and Hide the Labels

The data is the UCI Wine dataset (Forina et al.), loaded with `load_wine(as_frame=True)`. According to `wine.DESCR`, it contains the results of a chemical analysis of 178 wines grown in the same region of Italy but coming from three different cultivars (classes of 59, 71 and 48 wines). For each wine, 13 quantities were measured: alcohol, malic acid, ash, alcalinity of ash, magnesium, total phenols, flavanoids, nonflavanoid phenols, proanthocyanins, colour intensity, hue, OD280/OD315 of diluted wines (a measure of protein/phenol content) and proline (an amino acid). There are no missing values.

The cultivar labels were stored in `cultivar` and **not used** until B6.

### Scales (from `X.describe()`)

| Measurement | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| proline | 746.9 | 314.9 | 278 | 1680 |
| magnesium | 99.7 | 14.3 | 70 | 162 |
| alcalinity_of_ash | 19.5 | 3.34 | 10.6 | 30.0 |
| color_intensity | 5.06 | 2.32 | 1.28 | 13.0 |
| alcohol | 13.0 | 0.81 | 11.0 | 14.8 |
| ash | 2.37 | 0.27 | 1.36 | 3.23 |
| hue | 0.96 | 0.23 | 0.48 | 1.71 |
| nonflavanoid_phenols | 0.36 | 0.12 | 0.13 | 0.66 |

**Proline** has by far the largest range (≈ 1400) and standard deviation (≈ 315), followed by magnesium (std ≈ 14). The smallest are nonflavanoid phenols (std ≈ 0.12), hue (≈ 0.23) and ash (≈ 0.27). The proline variance is more than a million times larger than the nonflavanoid-phenol variance.

## B2 — PCA on the Raw Data

| | Value |
|---|---:|
| Explained variance ratio of PC1 | 0.9981 |
| Explained variance ratio of PC2 | 0.0017 |

PC1 loadings (sorted by |value|): proline **0.9998**, magnesium 0.018, alcalinity_of_ash −0.005, color_intensity 0.002, alcohol 0.002, … (all others < 0.002).

PC1 is almost exactly the proline axis. PCA looks for the direction of largest variance, and it does not rescale the columns. As seen in B1, proline is measured in numbers of order 1000 and has a variance about 100000 times bigger than most other columns, so it dominates the total variance only because of its units.

I would **not** accept this PC1 as "the main chemical difference between the wines". It reflects the choice of units, not chemistry: if proline were measured in g/L instead of mg/L, PC1 would be something else.

## B3 — Scale, then PCA Again

After `Z = scaler.fit_transform(X)`, every column has mean ≈ 0 (≈ 1e-15) and standard deviation exactly 1.

| PC | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ratio | 0.362 | 0.192 | 0.111 | 0.071 | 0.066 | 0.049 | 0.042 | 0.027 | 0.022 | 0.019 | 0.017 | 0.013 | 0.008 |
| Cumulative | 0.362 | 0.554 | 0.665 | 0.736 | 0.802 | 0.851 | 0.893 | 0.920 | 0.942 | 0.962 | 0.979 | 0.992 | 1.000 |

Scree plot: `results/B3_scree.png`

- **8 components** are needed to keep 90% of the variance.
- The PC1–PC2 plane keeps **55.4%** of the variance.

Now the variance is spread over many components, because every measurement counts equally.

### Loadings

| PC1 | loading | | PC2 | loading |
|---|---:|---|---|---:|
| flavanoids | +0.423 | | color_intensity | +0.530 |
| total_phenols | +0.395 | | alcohol | +0.484 |
| od280/od315 | +0.376 | | proline | +0.365 |
| proanthocyanins | +0.313 | | ash | +0.316 |
| nonflavanoid_phenols | −0.299 | | magnesium | +0.300 |
| hue | +0.297 | | hue | −0.279 |
| proline | +0.287 | | malic_acid | +0.225 |
| malic_acid | −0.245 | | od280/od315 | −0.164 |
| alcalinity_of_ash | −0.239 | | total_phenols | +0.065 |
| alcohol | +0.144 | | proanthocyanins | +0.039 |
| magnesium | +0.142 | | nonflavanoid_phenols | +0.029 |
| color_intensity | −0.089 | | alcalinity_of_ash | −0.011 |
| ash | −0.002 | | flavanoids | −0.003 |

**PC1 is a "phenolic richness" axis.** Wines on the positive side are rich in flavanoids, total phenols, proanthocyanins and OD280/OD315 (phenolic compounds and proteins), and have a higher hue. Wines on the negative side have more nonflavanoid phenols, more malic acid (more acidic) and higher alcalinity of ash.

**PC2 is a "strength and colour" axis.** Wines on the positive side have strong colour, high alcohol, high proline, more ash and magnesium. Wines on the negative side are light-coloured, less alcoholic, with low proline and a higher hue.

### Unlabelled scatter

Plot: `results/B3_pca_scatter.png`

The wines form a curved band with **three groups** visible by eye: one on the left (negative PC1, positive PC2), one at the bottom middle (PC2 negative), and one on the right (positive PC1, positive PC2).

## B4 — K-Means

### (a) Different initialisations (k = 3, n_init = 1)

| random_state | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Inertia | 1277.93 | 1278.76 | 1277.93 | 1277.93 | 1279.97 | 1278.76 | 1282.46 | 1278.76 |

The values differ because K-Means starts from random initial centres and then only goes "downhill": each assign–update step lowers the inertia until it stops in a **local minimum**. Different starts can end in different local minima. With `n_init=10`, the algorithm runs 10 times from different starts and keeps the run with the lowest inertia, so it is much more likely to find the best solution (here 1277.93).

### (b) Elbow method (n_init = 10)

| k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Inertia | 2314 | 1659 | 1278 | 1181 | 1110 | 1044 | 996 | 945 | 913 | 865 |

Plot: `results/B4_elbow.png`

Going from k = 1 to 2 saves 655 and from 2 to 3 saves 381, but from 3 to 4 only 97, and every later step saves less than 100. The curve bends clearly at **k = 3**, which also matches the three groups seen by eye in B3. So **k = 3** was chosen.

The inertia cannot simply be minimised: it **always decreases** when k increases, and with k = 178 (each wine its own cluster) it would be 0. Minimising it would give meaningless clusters. The elbow is where adding clusters stops giving a big improvement.

## B5 — What Are the Clusters?

Cluster sizes: **65, 51, 62** wines.

Cluster centres in real units:

| Measurement | Cluster 0 | Cluster 1 | Cluster 2 |
|---|---:|---:|---:|
| alcohol | 12.25 | 13.13 | 13.68 |
| malic_acid | 1.90 | 3.31 | 2.00 |
| ash | 2.23 | 2.42 | 2.47 |
| alcalinity_of_ash | 20.06 | 21.24 | 17.46 |
| magnesium | 92.7 | 98.7 | 108.0 |
| total_phenols | 2.25 | 1.68 | 2.85 |
| flavanoids | 2.05 | 0.82 | 3.00 |
| nonflavanoid_phenols | 0.36 | 0.45 | 0.29 |
| proanthocyanins | 1.62 | 1.15 | 1.92 |
| color_intensity | 2.97 | 7.23 | 5.45 |
| hue | 1.06 | 0.69 | 1.07 |
| od280/od315 | 2.80 | 1.70 | 3.16 |
| proline | 510 | 619 | 1100 |

- **Cluster 0 (65 wines):** light wines, with the lowest alcohol (12.3%), the weakest colour (3.0) and low proline (510), with medium phenol content.
- **Cluster 1 (51 wines):** dark, acidic wines, low in phenols, with the strongest colour (7.2), the most malic acid (3.3), the lowest flavanoids (0.8) and the lowest hue (0.69).
- **Cluster 2 (62 wines):** strong, phenol-rich wines, with the highest alcohol (13.7%), very high proline (1100), the most flavanoids (3.0) and total phenols.

Plot coloured by cluster: `results/B5_clusters.png`. The clusters match the three groups seen by eye on the PC1–PC2 plane: cluster 2 on the phenol-rich side (positive PC1), cluster 1 on the opposite side, and cluster 0 at the bottom (low colour/alcohol, negative PC2).

## B6 — The Reveal

Crosstab, K-Means on scaled data (rows = true cultivar, columns = cluster):

| cultivar \ cluster | 0 | 1 | 2 |
|---|---:|---:|---:|
| 0 | 0 | 0 | 59 |
| 1 | 65 | 3 | 3 |
| 2 | 0 | 48 | 0 |

Crosstab, K-Means on raw data:

| cultivar \ cluster | 0 | 1 | 2 |
|---|---:|---:|---:|
| 0 | 0 | 46 | 13 |
| 1 | 50 | 1 | 20 |
| 2 | 19 | 0 | 29 |

Crosstab, K-Means on the first two PCs of the scaled data:

| cultivar \ cluster | 0 | 1 | 2 |
|---|---:|---:|---:|
| 0 | 0 | 59 | 0 |
| 1 | 65 | 5 | 1 |
| 2 | 0 | 0 | 48 |

### Agreement (`results/B_agreement.csv`)

| K-Means version | Agreement |
|---|---:|
| Scaled data (13 features) | **0.966** |
| Raw, unscaled data | 0.702 |
| First 2 PCs of scaled data | **0.966** |

- **Raw data (0.70):** as found in B2, without scaling, distances are dominated by proline. K-Means then cuts the wines almost only by proline level. Proline separates cultivar 0 (high proline) quite well, but cultivars 1 and 2 overlap in proline, so they are mixed.
- **Scaled data (0.97):** all 13 measurements contribute equally, so the phenol, colour and acidity differences found in B3 can be used. Only 6 of 178 wines are misplaced.
- **First 2 PCs (0.97):** the same agreement with only 2 numbers per wine. B3 showed that PC1 (phenols) and PC2 (colour/alcohol) already separate the three groups visually. The other 11 components carry 45% of the variance, but mostly variation *within* cultivars, which does not help to separate them.

K-Means never saw the labels, but it recovered the three cultivars with 96.6% agreement. This means that the three grape varieties have **clearly different chemical signatures**: cultivar 0 is strong and phenol-rich with high proline, cultivar 1 is light and low in alcohol and colour, and cultivar 2 is dark, acidic and poor in flavanoids. The grape variety is the main source of chemical variation in these wines.

## B7 — Automate the Lab with Snakemake

The `Snakefile` has four rules:

| Rule | Needs | Produces |
|---|---|---|
| all | results/A_metrics.csv, results/B_agreement.csv | — |
| fetch | — | data/concrete.csv |
| session_a | data/concrete.csv, sessionA.py | results/A_metrics.csv |
| session_b | sessionB.py | results/B_agreement.csv |

**(1) `snakemake -n`** (dry run) printed the plan without running anything: the jobs to run, with the reason for each (e.g. `session_a`, reason: *Updated input files: sessionA.py*, then `all`).

**(2) After deleting `data/` and `results/`, `snakemake --cores 1`** ran all 4 jobs: `fetch` → `session_a` and `session_b` → `all` ("4 of 4 steps (100%) done"). Snakemake found the order by itself from the input/output files, and created the missing folders.

**(3) Running the same command again** reported:

```text
Nothing to be done (all requested files are present and up to date).
```

All output files exist and each is newer than its inputs, so there is nothing to rebuild.

**(4) After changing one hyperparameter in `sessionA.py`** (K of the final KNN, 7 → 5), only **`session_a`** and **`all`** were rerun ("2 of 2 steps"), with the reason *Updated input files: sessionA.py*. `session_b` was not rerun, because none of its inputs changed. **`fetch` was not rerun** because its output `data/concrete.csv` still exists and the rule has no inputs that changed: `sessionA.py` is an input of `session_a`, not of `fetch`. This is why the download was kept in its own script: editing the analysis never triggers a new download, and the analysis does not need the internet. (K was then set back to 7, and the pipeline was run again.)

**One command to reproduce all of PW4:**

```bash
snakemake --cores 1
```

## BONUS — What Do Labels Buy You?

Split: `test_size=0.25`, `random_state=42`, `stratify=cultivar` (45 test wines).

| Model | Test accuracy |
|---|---:|
| StandardScaler + KNN(5) | 0.933 |
| StandardScaler + PCA(2) + KNN(5) | 0.933 |
| Unsupervised K-Means on scaled data (B6 agreement) | 0.966 |

The supervised models are not better than the unsupervised clustering here, and using only 2 PCs does not reduce the accuracy. This confirms that the cultivars are well separated by chemistry.

The comparison is **not completely fair**:
- The K-Means agreement was computed on **all 178 wines**, the same wines it was fitted on. There is no separate test set. The KNN accuracy is measured on 45 **unseen** wines.
- The agreement score lets each cluster pick its best-matching cultivar **after** looking at the labels, which is an optimistic matching. KNN must predict the label directly.
- With only 45 test wines, one wrong wine changes the accuracy by 2.2 points, so 0.933 vs 0.966 is within the noise.
