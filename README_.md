# MSCS 634 – Lab 4: Regression Analysis with Regularization Techniques

**Name:** [ Monalisa Suresh Patil]  
**Course:**Advanced Big Data and Data Mining (MSCS-634-B01)
**Assignment:** Lab 4

---

## Purpose

This lab explores and compares five regression techniques applied to the **scikit-learn Diabetes Dataset**, a real-world medical dataset where the goal is to predict disease progression one year after baseline measurements.

The models implemented and compared are:

| # | Model | Key Idea |
|---|---|---|
| 1 | Simple Linear Regression | Single predictor (BMI) |
| 2 | Multiple Linear Regression | All 10 features |
| 3 | Polynomial Regression | Degree 1–5, nonlinear extension |
| 4 | Ridge Regression | L2 regularization, shrinks all coefficients |
| 5 | Lasso Regression | L1 regularization, drives some coefficients to zero |

Each model is evaluated using **MAE, MSE, RMSE, and R²** and visualized with scatter plots, regression curves, and coefficient comparison charts.

---

## Key Insights

### 1. Single Feature Is Insufficient
Using only BMI in Simple Linear Regression achieved an R² of approximately **0.33**. While BMI is the most correlated individual predictor, a single feature cannot capture the complexity of disease progression.

### 2. Multiple Regression Improves Performance
Including all 10 features brought R² up to ~**0.47**. Features `bmi`, `s5` (serum triglycerides), and `bp` (blood pressure) showed the strongest positive relationship with the target variable.

### 3. Polynomial Regression Demonstrates Overfitting
- **Degree 1–2**: Slight improvement over linear, minimal overfitting.
- **Degree 3–5**: Training R² climbs while test R² plateaus or drops — a textbook bias-variance tradeoff. This demonstrates why regularization is necessary.

### 4. Ridge Regression Handles Multicollinearity
Ridge (L2 penalty) shrinks all coefficients smoothly and performs comparably to OLS while being more stable when features are correlated. Best performance observed around **alpha = 0.1**.

### 5. Lasso Performs Feature Selection
Lasso (L1 penalty) drives the coefficients of less informative features exactly to zero, producing a **sparse, interpretable model** — highly valuable in clinical settings where fewer predictors reduce testing cost and improve explainability.

### 6. The Dataset Has a Moderate Predictability Ceiling
All linear models plateau near R² ≈ 0.48. The inherent noise and complexity of the Diabetes dataset suggest that **nonlinear ensemble models** (Random Forest, Gradient Boosting, XGBoost) would likely outperform any linear approach.

---

## Challenges and Decisions

### Challenge 1: Choosing the Best Single Feature for Simple Linear Regression
**Decision:** Used correlation analysis to select `bmi` as it had the strongest linear relationship with the target variable among all 10 features.

### Challenge 2: Degree Selection in Polynomial Regression
**Decision:** Tested degrees 1 through 5 and plotted Train vs. Test R² to clearly illustrate the overfitting phenomenon. Degree 2 was kept in the final comparison table as the best-performing polynomial degree.

### Challenge 3: Alpha Tuning for Ridge and Lasso
**Decision:** Evaluated alpha values across `[0.01, 0.1, 1.0, 10.0, 100.0]` and selected the best-performing alpha for each model based on test R². A log-scale plot was used to clearly visualize the effect of regularization strength.

### Challenge 4: Comparable Test Sets Across Models
**Decision:** Used `random_state=42` and the same 80/20 split throughout to ensure fair comparisons across all models.

---

## Repository Contents

```
MSCS_634_Lab_4/
├── Lab4_Regression_Analysis.ipynb   # Full Jupyter Notebook with all code, outputs, and analysis
└── README.md                        # This file
```

---

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/MSCS_634_Lab_4.git
   cd MSCS_634_Lab_4
   ```

2. Install dependencies (if not already installed):
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```

3. Launch the notebook:
   ```bash
   jupyter notebook Lab4_Regression_Analysis.ipynb
   ```

4. Run all cells (`Kernel → Restart & Run All`).

---

## Environment

- Python 3.10+
- scikit-learn 1.3+
- pandas, numpy, matplotlib, seaborn
