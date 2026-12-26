# -*- coding: utf-8 -*-
"""
المشروع التطبيقي المتكامل: التنبؤ بمخاطر فشل القلب (heart_failure_clinical_records_dataset.csv)
يدمج مفاهيم المحاضرات من 2 إلى 8:
- المحاضرة 2: Pandas & NumPy
- المحاضرة 4: LogisticRegression + Scaling + Confusion Matrix
- المحاضرة 6: Neural Network (MLPClassifier) + joblib
- المحاضرة 7: مقارنة نموذجين (Accuracy, Precision, Recall, F1, ROC/AUC)
- المحاضرة 8: K-Means Clustering + طريقة الكوع (Elbow Method)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)

# 1. قراءة البيانات واستكشافها (المحاضرة 2)
df = pd.read_csv("heart_failure_clinical_records_dataset.csv")
print("شكل البيانات:", df.shape)
print("عدد القيم المفقودة:", df.isnull().sum().sum())

X = df.drop("DEATH_EVENT", axis=1)
y = df["DEATH_EVENT"]

# 2. التقسيم المتوازن وتوحيد المقياس (المحاضرات 4 و6)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=0.8, random_state=7, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. تدريب النموذج الأول: الانحدار اللوجستي (المحاضرة 4)
model_lr = LogisticRegression(C=1.0, max_iter=1000, random_state=7)
model_lr.fit(X_train_scaled, y_train)
y_pred_lr = model_lr.predict(X_test_scaled)
y_prob_lr = model_lr.predict_proba(X_test_scaled)[:, 1]

# 4. تدريب النموذج الثاني: الشبكة العصبية MLP (المحاضرة 6)
model_mlp = MLPClassifier(
    hidden_layer_sizes=(16, 8),
    activation="relu",
    solver="adam",
    learning_rate_init=0.008,
    alpha=1.0,
    max_iter=500,
    random_state=42,
)
model_mlp.fit(X_train_scaled, y_train)
y_pred_mlp = model_mlp.predict(X_test_scaled)
y_prob_mlp = model_mlp.predict_proba(X_test_scaled)[:, 1]

# 5. مقارنة النموذجين (المحاضرة 7 - compare.py)
def summarize(name, y_true, y_pred, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "AUC": auc(fpr, tpr),
    }

comparison = pd.DataFrame([
    summarize("Logistic Regression", y_test, y_pred_lr, y_prob_lr),
    summarize("MLP Neural Network", y_test, y_pred_mlp, y_prob_mlp),
])
print("\n=== مقارنة النموذجين ===")
print(comparison.to_string(index=False))

# التحقق المتقاطع 5-Fold Cross Validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
X_all_scaled = scaler.fit_transform(X)
print(f"\n5-Fold CV (LR):  {cross_val_score(model_lr, X_all_scaled, y, cv=skf).mean()*100:.2f}%")
print(f"5-Fold CV (MLP): {cross_val_score(model_mlp, X_all_scaled, y, cv=skf).mean()*100:.2f}%")

# 6. التجميع غير الموجه K-Means + طريقة الكوع (المحاضرة 8)
sse = []
for k in range(1, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    km.fit(X_all_scaled)
    sse.append(km.inertia_)

km_final = KMeans(n_clusters=3, n_init=10, random_state=42)
df["cluster"] = km_final.fit_predict(X_all_scaled)
print("\nمتوسط معدل الخطورة في كل عنقود (Cluster):")
print(df.groupby("cluster")["DEATH_EVENT"].agg(["count", "mean"]))

# 7. حفظ الحزمة الكاملة للاستخدام لاحقاً (المحاضرة 6)
joblib.dump(
    {"lr": model_lr, "mlp": model_mlp, "scaler": scaler, "features": list(X.columns)},
    "heart_ai_bundle.joblib",
)
print("\nتم حفظ النماذج في heart_ai_bundle.joblib")

# 8. رسم منحنى ROC للمقارنة
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
fpr_mlp, tpr_mlp, _ = roc_curve(y_test, y_prob_mlp)
plt.figure(figsize=(8, 6))
plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {auc(fpr_lr, tpr_lr):.3f})", linewidth=2.5)
plt.plot(fpr_mlp, tpr_mlp, label=f"MLP Neural Network (AUC = {auc(fpr_mlp, tpr_mlp):.3f})", linewidth=2.5)
plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("مقارنة منحنى ROC بين النموذجين")
plt.legend()
plt.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig("roc_comparison.png", dpi=150)
plt.show()
