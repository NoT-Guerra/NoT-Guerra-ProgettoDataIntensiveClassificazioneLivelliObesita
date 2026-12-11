# Obesity Level Classification from Eating Habits and Physical Condition

A machine learning project for the *Data Intensive Applications* course at the University of Bologna. It predicts a person's obesity level (7 classes, from *Insufficient Weight* to *Obesity Type III*) from eating habits, lifestyle and physical attributes.

The full analysis is in a single Jupyter notebook (written in Italian): [`ElaboratoDataIntensiveClassificazioneLivelliObesita.ipynb`](ElaboratoDataIntensiveClassificazioneLivelliObesita.ipynb).

## Dataset

[Estimation of Obesity Levels Based on Eating Habits and Physical Condition](https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition) (UCI Machine Learning Repository, id 544): 2,111 records with 16 input features (age, gender, height, weight, family history, eating habits such as high-calorie food and vegetable intake, physical activity, transport, alcohol, and more). The target is `NObeyesdad`. The notebook downloads the dataset automatically through the `ucimlrepo` package.

## Pipeline

1. **Feature engineering**: adds the **BMI** (weight / height²).
2. **Exploratory data analysis**: target balance (~14% per class), distributions, correlation matrix, conditional scatter plots and box plots.
3. **Preprocessing**: `StandardScaler` for numeric features and `OneHotEncoder(drop='first')` for categorical ones, inside a `ColumnTransformer` / `Pipeline` to avoid data leakage.
4. **Redundancy check**: dropping `Weight` and `Height` and keeping only BMI gives the same accuracy, so the reduced feature set is used from then on.
5. **Baseline comparison** (80/20 split): RBF SVM, KNN, Decision Tree, Random Forest, XGBoost.
6. **Nested cross-validation** (5-fold outer, 3-fold inner `GridSearchCV`) on the two best models.
7. **Final model**: tuned XGBoost, evaluated with a classification report and confusion matrix.
8. **Feature importance** and **qualitative error analysis**.
9. **Habits-only experiment**: the same comparison without `Weight`, `Height` and `BMI`, since the target classes are defined by BMI thresholds.

## Results

| Model | Accuracy |
|---|---|
| KNN (baseline) | 0.816 |
| SVM, RBF kernel (baseline) | 0.929 |
| Random Forest (baseline) | 0.967 |
| Decision Tree (baseline) | 0.979 |
| XGBoost (baseline) | 0.981 |
| Random Forest (nested CV, mean) | 0.975 |
| **XGBoost (nested CV, mean)** | **0.980** |
| **XGBoost (tuned, test set)** | **0.99** |

Best XGBoost parameters: `learning_rate=0.05`, `max_depth=5`, `n_estimators=150`.

Main findings:

- BMI is by far the most important feature (about 49% of the relative importance).
- The few errors happen only between **adjacent** classes (e.g. *Overweight Level I* vs *Level II*), close to the BMI thresholds that define the classes.
- The extreme classes (*Insufficient Weight*, *Obesity Type III*) are classified almost perfectly.
- About 77% of the UCI dataset is synthetic (generated with SMOTE to balance the classes), which makes the classes almost linearly separable by construction. The notebook discusses this as the main limit of the study.

### Without body measurements

The 7 classes are defined by BMI thresholds, so a model that sees weight and height (or BMI) is close to reading the answer. Section 10 of the notebook removes `Weight`, `Height` and `BMI` and predicts the class from habits and demographics only.

| Model (habits only) | Accuracy |
|---|---|
| Majority class | 0.166 |
| KNN | 0.726 |
| Decision Tree | 0.742 |
| SVM, RBF kernel | 0.764 |
| Random Forest | 0.853 |
| XGBoost | 0.861 |
| XGBoost (nested CV, mean) | 0.843 |
| **Random Forest (nested CV, mean)** | **0.858** |
| **Random Forest (tuned, test set)** | **0.86** |

- Habits carry a real signal: about 86% against 17% for the majority class.
- Single-threshold models (Decision Tree, SVM) lose about 20 points. Ensembles hold up better because they combine many weak features.
- The most informative features become age, vegetable intake (`FCVC`), physical activity (`FAF`), screen time (`TUE`), number of meals (`NCP`) and water intake (`CH2O`).
- *Normal Weight* and the two overweight levels are the hardest to separate. The extreme classes stay above 0.9 F1.

## Tech stack

Python, Jupyter, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn, `ucimlrepo`.

## How to run

Open the notebook in **Google Colab** or a local Jupyter environment and run all cells. The first cell installs the dependencies:

```bash
pip install -r requirements.txt
jupyter notebook
```

## Author

Nicholas Guerra ([@NoT-Guerra](https://github.com/NoT-Guerra))
