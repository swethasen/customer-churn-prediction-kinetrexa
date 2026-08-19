import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

df = pd.read_csv("data/customer_churn.csv")
X = df.drop(columns=["churn"])
y = df["churn"]

cat = ["contract","internet_service","tech_support"]
num = ["tenure_months","monthly_charges","senior_citizen","dependents"]
preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ("num", StandardScaler(), num)
])
model = Pipeline([
    ("preprocess", preprocess),
    ("classifier", RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced", n_jobs=-1))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=.2, random_state=42, stratify=y
)
model.fit(X_train, y_train)
pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:,1]

print("Customer Churn Prediction Evaluation")
print(f"Accuracy:  {accuracy_score(y_test,pred):.4f}")
print(f"Precision: {precision_score(y_test,pred):.4f}")
print(f"Recall:    {recall_score(y_test,pred):.4f}")
print(f"F1:        {f1_score(y_test,pred):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_test,prob):.4f}")

joblib.dump(model, "model/churn_model.joblib")
print("Saved model to model/churn_model.joblib")
