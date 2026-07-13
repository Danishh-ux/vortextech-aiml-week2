# Titanic Survival Prediction — Binary Classification

**AI & ML Internship Track — Week 2**

## What I Built

A binary classification model that predicts whether a Titanic passenger survived (`1`) or did not survive (`0`), based on passenger attributes like class, sex, age, fare, and family size.

The notebook (`titanic_classification.ipynb`) covers the full workflow:

1. Loading the Titanic dataset (via `seaborn.load_dataset('titanic')`)
2. Cleaning the data (handling missing `age`/`embarked` values, dropping redundant/leaky columns)
3. Encoding categorical features (`sex`, `embarked`, `alone`) into numeric form with `pd.get_dummies()`
4. Splitting the data into an 80/20 train/test split
5. Training a **Logistic Regression** model
6. Evaluating it with **accuracy, precision, recall, and F1-score**
7. Training a **Decision Tree Classifier** as a comparison model
8. Comparing both models side by side
9. A written summary interpreting the results and limitations

## Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression | ~0.80 | ~0.77 | ~0.73 | ~0.75 |
| Decision Tree | ~0.80 | ~0.83 | ~0.65 | ~0.73 |

(Exact values may vary slightly by environment/library version, but should be close to the above since `random_state=42` is fixed throughout.)

## How to Run

1. Clone this repo:
   ```bash
   git clone https://github.com/<your-username>/vortextech-aiml-week2.git
   cd vortextech-aiml-week2
   ```
2. Install dependencies:
   ```bash
   pip install pandas numpy seaborn matplotlib scikit-learn jupyter
   ```
3. Launch the notebook:
   ```bash
   jupyter notebook titanic_classification.ipynb
   ```
4. Run all cells from top to bottom (`Kernel > Restart & Run All`).

## Dataset

The Titanic dataset is loaded directly from `seaborn` (`sns.load_dataset('titanic')`), so no separate download is required — it will pull automatically when the notebook runs (internet connection needed the first time). A copy is also included as `titanic.csv` for reference.

## Files

- `titanic_classification.ipynb` — the full analysis and model notebook
- `titanic.csv` — a static copy of the dataset used
- `README.md` — this file
