import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("Train_data.csv")

# Convert labels: normal=0, anomaly=1
df["class"] = df["class"].apply(lambda x: 0 if x == "normal" else 1)

X = df.drop("class", axis=1)
y = df["class"]

# One-hot encode categorical features
X = pd.get_dummies(X, drop_first=True)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# =========================
# SCALE (ONLY FOR SVM)
# =========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# MODEL 1: SVM
# =========================
svm = SVC(
    kernel="rbf",
    C=2.0,
    gamma="scale",
    class_weight="balanced",
    probability=True,   # REQUIRED for ROC-AUC
    random_state=42
)

svm.fit(X_train_scaled, y_train)

y_pred_svm = svm.predict(X_test_scaled)
y_prob_svm = svm.predict_proba(X_test_scaled)[:, 1]

cm_svm = confusion_matrix(y_test, y_pred_svm)
roc_svm = roc_auc_score(y_test, y_prob_svm)

print("\nSVM ROC-AUC SCORE:", roc_svm)

# =========================
# MODEL 2: RANDOM FOREST
# =========================
rf = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:, 1]

cm_rf = confusion_matrix(y_test, y_pred_rf)
roc_rf = roc_auc_score(y_test, y_prob_rf)

print("RANDOM FOREST ROC-AUC SCORE:", roc_rf)

# =========================
# CONFUSION MATRICES (VISUALISED)
# =========================
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].imshow(cm_svm)
axes[0].set_title("SVM Confusion Matrix")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

for i in range(2):
    for j in range(2):
        axes[0].text(j, i, cm_svm[i, j], ha="center", va="center")

axes[1].imshow(cm_rf)
axes[1].set_title("Random Forest Confusion Matrix")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")

for i in range(2):
    for j in range(2):
        axes[1].text(j, i, cm_rf[i, j], ha="center", va="center")

plt.tight_layout()
plt.show()
