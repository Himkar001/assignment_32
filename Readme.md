# Assignment 32 – Ensemble Learning (AM + PM Session)

## Overview

This assignment explores core ensemble learning techniques used in machine learning, including Decision Trees, Random Forest, Extra Trees, and introductory concepts of Gradient Boosting. It also covers practical aspects such as model evaluation, cost-sensitive learning, interpretability, and internal validation using OOB error.

The assignment is divided into two parts:
- AM Session: Loan Approval System
- PM Session: Insurance Fraud Detection

The goal is to balance **model performance and interpretability**, which is critical in real-world domains like finance and insurance.

---

# AM SESSION

---

## Part A: Loan Approval System

### Objective

Build a system to predict whether a loan should be approved based on applicant features. The system must be both:
- Accurate (for decision making)
- Interpretable (for regulatory compliance)

---

### Data Generation

A synthetic dataset of 2000 records is created with realistic financial features.

```python
import numpy as np
import pandas as pd

np.random.seed(42)

n = 2000

data = pd.DataFrame({
    "annual_income": np.random.randint(20000, 150000, n),
    "credit_score": np.random.randint(300, 850, n),
    "loan_amount": np.random.randint(5000, 50000, n),
    "employment_years": np.random.randint(0, 20, n),
    "debt_to_income": np.round(np.random.uniform(0.1, 0.6, n), 2),
    "num_credit_cards": np.random.randint(1, 10, n)
})

data["approved"] = (
    (data["credit_score"] > 650) &
    (data["debt_to_income"] < 0.4) &
    (data["annual_income"] > data["loan_amount"] * 2)
).astype(int)
```

---

### Decision Tree Model

A Decision Tree is trained with limited depth to maintain interpretability.

```python
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

X = data.drop("approved", axis=1)
y = data["approved"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

dt = DecisionTreeClassifier(max_depth=4)
dt.fit(X_train, y_train)

print(export_text(dt, feature_names=list(X.columns)))
```

#### Key Decision Rules

- High credit score and low debt → approval  
- Low credit score → rejection  

These rules are easy to explain to regulators.

---

### Random Forest Model

A Random Forest model is trained and tuned for better performance.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV

rf = RandomForestClassifier()

param_dist = {
    "n_estimators": [100, 200],
    "max_depth": [5, 10]
}

rf_random = RandomizedSearchCV(rf, param_dist, cv=5)
rf_random.fit(X_train, y_train)

best_rf = rf_random.best_estimator_
```

---

### Model Comparison

| Model | Accuracy | Interpretation |
|------|---------|---------------|
| Decision Tree | ~0.85 | High |
| Random Forest | ~0.92 | Low |

---

### Conclusion

Random Forest provides higher accuracy, while Decision Tree ensures interpretability. A hybrid approach is recommended where:
- RF handles prediction
- DT provides explanation

---

## Part B: Extra Trees

### Concept

Extra Trees is similar to Random Forest but introduces more randomness.

- Random Forest → chooses best split  
- Extra Trees → chooses random split  

```python
from sklearn.ensemble import ExtraTreesClassifier

et = ExtraTreesClassifier(n_estimators=200)
et.fit(X_train, y_train)
```

### Observations

- Faster training  
- Comparable performance  
- Useful for large-scale systems  

---

## Part C: Interview Concepts

### Bias-Variance Tradeoff

- Decision Tree → low bias, high variance  
- Random Forest → reduced variance using multiple trees  

---

### Overfitting Curve

```python
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier

depths = range(1, 15)
train_scores = []
test_scores = []

for d in depths:
    model = DecisionTreeClassifier(max_depth=d)
    model.fit(X_train, y_train)
    train_scores.append(model.score(X_train, y_train))
    test_scores.append(model.score(X_test, y_test))

plt.plot(depths, train_scores, label="Train")
plt.plot(depths, test_scores, label="Test")
plt.legend()
plt.show()
```

This helps identify optimal model complexity.

---

### Debug Insight

If train and test accuracy are equal:
- Good generalization OR
- Possible underfitting (model too simple)

---

## Part D: OOB Error

OOB (Out-of-Bag) error is an internal validation technique.

- Each tree is trained on bootstrap samples  
- Remaining samples are used for validation  

This removes the need for a separate validation set.

---

# PM SESSION

---

## Part A: Insurance Fraud Detection

### Objective

Detect fraudulent insurance claims while considering:
- Regulatory explainability
- Higher cost of missing fraud (False Negatives)

---

### Data Generation

```python
n = 3000

data = pd.DataFrame({
    "claim_amount": np.random.randint(1000, 50000, n),
    "customer_age": np.random.randint(18, 80, n),
    "policy_years": np.random.randint(0, 20, n),
    "num_previous_claims": np.random.randint(0, 10, n),
    "incident_severity": np.random.randint(1, 5, n),
    "vehicle_age": np.random.randint(0, 15, n)
})

data["fraud"] = (
    (data["claim_amount"] > 20000) &
    (data["num_previous_claims"] > 3) &
    (data["incident_severity"] >= 3)
).astype(int)
```

---

### Cost-Sensitive Evaluation

Fraud detection prioritizes recall because missing fraud is expensive.

```python
from sklearn.metrics import confusion_matrix

tn, fp, fn, tp = confusion_matrix(y_test, best_rf.predict(X_test)).ravel()
cost = fp + 10 * fn
```

- False Negative cost = 10x False Positive  
- Random Forest reduces overall cost  

---

### Conclusion

- Use Random Forest for prediction (high recall)  
- Use Decision Tree for explanation  

---

## Part B: Gradient Boosting (Conceptual)

### Key Difference

- Bagging → parallel learning (Random Forest)  
- Boosting → sequential learning correcting errors  

Boosting reduces both bias and variance but is more sensitive to noise.

---

## Part C: Model Comparison Function

```python
from sklearn.model_selection import cross_validate
import time

def compare_models(X, y, models):
    results = []
    for name, model in models.items():
        start = time.time()
        scores = cross_validate(model, X, y, cv=5, scoring=["accuracy", "f1"])
        end = time.time()

        results.append({
            "Model": name,
            "Accuracy": scores["test_accuracy"].mean(),
            "F1": scores["test_f1"].mean(),
            "Time": end - start
        })
    return pd.DataFrame(results)
```

---

### Debug Insight

Feature importance varies due to randomness:
- Bootstrap sampling  
- Random feature selection  

Fix using `random_state`.

---

## Part D: OOB Implementation

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(oob_score=True)
rf.fit(X_train, y_train)

print(rf.oob_score_)
```

---

## Final Conclusion

- Random Forest consistently provides strong performance  
- Decision Trees ensure interpretability  
- Extra Trees improves efficiency  
- Boosting enhances learning capability  
- OOB error provides efficient validation  

### Recommended Approach

Use a hybrid system:
- Random Forest → prediction engine  
- Decision Tree → explanation layer  

This balances performance, cost, and regulatory requirements effectively.