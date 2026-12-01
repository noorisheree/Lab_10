
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier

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
numeric = ["age", "balance"]
categorical = ["job", "housing"]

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

# Step 4: Preprocess numerical and categorical data
preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])

# Step 5: Create KNN Pipeline
knn = Pipeline([
    ("prepare", preprocessing),
    ("model", KNeighborsClassifier(n_neighbors=3))
])

# Step 6: Train the model
knn.fit(X_train, y_train)

# Step 7: Make predictions
predicted = knn.predict(X_test)
probability = knn.predict_proba(X_test)[:, 1]

# Step 8: Evaluate the model
cm = confusion_matrix(y_test, predicted)

precision = precision_score(y_test, predicted, zero_division=0)
recall = recall_score(y_test, predicted, zero_division=0)
f1 = f1_score(y_test, predicted, zero_division=0)
auc = roc_auc_score(y_test, probability)

print("\nKNN Classification Results")
print("--------------------------")
print("Confusion Matrix:\n", cm)
print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1-score:", round(f1, 3))
print("ROC-AUC:", round(auc, 3))

# Step 9: Explain False Positive and False Negative
print("\nFalse Positive (FP):")
print("The model predicts that a customer will subscribe, but the customer does not.")

print("\nFalse Negative (FN):")
print("The model predicts that a customer will not subscribe, but the customer actually does.")