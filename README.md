# Obesity Level Classification from Eating Habits and Physical Condition

A machine learning project for the *Data Intensive Applications* course at the University of Bologna. It predicts a person's obesity level (7 classes, from *Insufficient Weight* to *Obesity Type III*) from eating habits, lifestyle and physical attributes.

The full analysis is in a single Jupyter notebook (written in Italian): [`ElaboartoDataIntensiveClassificazioneLivelliObesità.ipynb`](ElaboartoDataIntensiveClassificazioneLivelliObesità.ipynb).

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

## Tech stack

Python, Jupyter, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn, `ucimlrepo`.

## How to run

Open the notebook in **Google Colab** or a local Jupyter environment and run all cells. The first cell installs the dependencies:

```bash
pip install ucimlrepo xgboost pandas numpy matplotlib seaborn scikit-learn
jupyter notebook
```

## Author

Nicholas Guerra ([@NoT-Guerra](https://github.com/NoT-Guerra))
