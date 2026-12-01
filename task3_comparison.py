
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Step 1: Load the dataset
df = pd.read_csv("bank.csv", sep=";")

print("Dataset rows:", len(df))

# Step 2: Select input features and target
numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# Step 3: Split data into training (60%) and temporary (40%)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

# Step 4: Split temporary data into validation (20%) and test (20%)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))

# Step 5: Create preprocessing pipeline
def create_preprocessing():

    return ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])


# Step 6: Define six candidate models
candidates = [
    ("KNN", 3, KNeighborsClassifier(n_neighbors=3)),
    ("KNN", 5, KNeighborsClassifier(n_neighbors=5)),
    ("KNN", 9, KNeighborsClassifier(n_neighbors=9)),
    ("Decision Tree", 3, DecisionTreeClassifier(max_depth=3, random_state=42)),
    ("Decision Tree", 5, DecisionTreeClassifier(max_depth=5, random_state=42)),
    ("Decision Tree", 8, DecisionTreeClassifier(max_depth=8, random_state=42))
]

results = []

# Step 7: Train and evaluate all six models on validation data
print("\nValidation F1-scores")
print("-----------------------------")

for name, setting, classifier in candidates:

    model = Pipeline([
        ("prepare", create_preprocessing()),
        ("model", classifier)
    ])

    model.fit(X_train, y_train)

    predicted = model.predict(X_val)
    f1 = f1_score(y_val, predicted, zero_division=0)

    print(f"{name} ({setting}): {f1:.3f}")

    results.append((f1, name, setting, model))


# Step 8: Select the model with the highest validation F1-score
best_f1, best_name, best_setting, best_model = max(
    results, key=lambda item: item[0]
)

print("\nBest Model Selected")
print("-----------------------------")
print("Classifier:", best_name)
print("Selected setting:", best_setting)
print("Validation F1-score:", round(best_f1, 3))


# Step 9: Evaluate the selected model on test data
predicted = best_model.predict(X_test)
probability = best_model.predict_proba(X_test)[:, 1]

cm = confusion_matrix(y_test, predicted)

precision = precision_score(y_test, predicted, zero_division=0)
recall = recall_score(y_test, predicted, zero_division=0)
f1 = f1_score(y_test, predicted, zero_division=0)
auc = roc_auc_score(y_test, probability)

print("\nFinal Test Results")
print("-----------------------------")
print("Confusion Matrix:\n", cm)
print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1-score:", round(f1, 3))
print("ROC-AUC:", round(auc, 3))


# Step 10: Conclusion
fn = cm[1, 0]

print("\nConclusion")
print("-----------------------------")
print(f"The model has {fn} false negatives.")
print("False negatives are customers who subscribed but were predicted as not subscribed.")
print(f"The model's recall is {recall:.3f}, showing the proportion of actual subscribers correctly identified.")