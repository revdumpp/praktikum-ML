from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
data_path = BASE_DIR / "data" / "diabetes.csv"
models_dir = BASE_DIR / "models"
models_dir.mkdir(exist_ok=True)

df = pd.read_csv(data_path)

X = df.drop(columns=["Outcome"])
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

kolom_nol = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
median_train = {}

X_train_clean = X_train.copy()
X_test_clean = X_test.copy()

for col in kolom_nol:
  med = X_train_clean.loc[X_train_clean[col] != 0, col].median()
  median_train[col] = float(med)
  X_train_clean[col] = X_train_clean[col].replace(0, med)
  X_test_clean[col] = X_test_clean[col].replace(0, med)


def tambah_fitur(frame):
  out = frame.copy()
  out["BMI_Category"] = pd.cut(
      out["BMI"],
      bins=[-np.inf, 18.5, 25.0, 30.0, np.inf],
      labels=[0, 1, 2, 3],
  ).astype(int)
  out["Age_Group"] = pd.cut(
      out["Age"],
      bins=[-np.inf, 30, 50, np.inf],
      labels=[0, 1, 2],
  ).astype(int)
  return out


X_train_fe = tambah_fitur(X_train_clean)
X_test_fe = tambah_fitur(X_test_clean)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_fe)
X_test_scaled = scaler.transform(X_test_fe)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rf = RandomForestClassifier(
    n_estimators=200, max_depth=8, min_samples_split=5, random_state=42
)
svm = SVC(C=1.0, kernel="rbf", probability=True, random_state=42)
mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32), max_iter=500, alpha=0.01, random_state=42
)

rf.fit(X_train_fe, y_train)
svm.fit(X_train_scaled, y_train)
mlp.fit(X_train_scaled, y_train)

kandidat = [
    ("Random Forest", rf, X_test_fe, False),
    ("SVM", svm, X_test_scaled, True),
    ("MLP", mlp, X_test_scaled, True),
]

skor_test = []
for nama, mdl, X_ev, pakai_sc in kandidat:
  prob = mdl.predict_proba(X_ev)[:, 1]
  auc = roc_auc_score(y_test, prob)
  cv_auc = cross_val_score(
      mdl,
      X_train_scaled if pakai_sc else X_train_fe,
      y_train,
      cv=cv,
      scoring="roc_auc",
  ).mean()
  skor_test.append((auc, cv_auc, nama, mdl, pakai_sc))
  print(f"{nama:14s} | CV ROC-AUC: {cv_auc:.4f} | Test ROC-AUC: {auc:.4f}")

skor_test.sort(key=lambda item: item[0], reverse=True)
terbaik_auc, _, nama_terbaik, model_terbaik, pakai_scaler = skor_test[0]

artefak_web = {
    "model_name": nama_terbaik,
    "model": model_terbaik,
    "scaler": scaler,
    "use_scaler": pakai_scaler,
    "medians": median_train,
    "feature_columns": list(X_train_fe.columns),
}

out_file = models_dir / "paket_model_diabetes.joblib"
joblib.dump(artefak_web, out_file)
print(
    f"\nSelesai! Model terbaik: {nama_terbaik} (Test ROC-AUC: {terbaik_auc:.4f})"
)
print(f"Tersimpan di: {out_file}")