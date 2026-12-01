
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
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
numeric = ["balance", "campaign"]
categorical = ["education", "marital"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# Step 3: Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Train/test rows:", len(X_train), "/", len(X_test))


# Step 4: Create preprocessing pipeline
preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])


# Step 5: Create a function to train and evaluate the model
def evaluate_tree(depth):

    tree = Pipeline([
        ("prepare", preprocessing),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    # Train the model
    tree.fit(X_train, y_train)

    # Make predictions
    predicted = tree.predict(X_test)
    probability = tree.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    cm = confusion_matrix(y_test, predicted)
    precision = precision_score(y_test, predicted, zero_division=0)
    recall = recall_score(y_test, predicted, zero_division=0)
    f1 = f1_score(y_test, predicted, zero_division=0)
    auc = roc_auc_score(y_test, probability)

    # Display results
    print(f"\nDecision Tree - Depth {depth}")
    print("-----------------------------")
    print("Confusion Matrix:\n", cm)
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1-score:", round(f1, 3))
    print("ROC-AUC:", round(auc, 3))

    return f1, auc


# Step 6: Evaluate Decision Tree with depth 4
f1_4, auc_4 = evaluate_tree(4)

# Step 7: Evaluate Decision Tree with depth 8
f1_8, auc_8 = evaluate_tree(8)


# Step 8: Compare both models
print("\nComparison Table")
print("-----------------------------")
print("Depth | F1-score | ROC-AUC")
print("-----------------------------")
print(f"4     | {f1_4:.3f}    | {auc_4:.3f}")
print(f"8     | {f1_8:.3f}    | {auc_8:.3f}")

if f1_4 > f1_8:
    print("\nDepth 4 has the better test F1-score.")
elif f1_8 > f1_4:
    print("\nDepth 8 has the better test F1-score.")
else:
    print("\nBoth depths have the same test F1-score.")