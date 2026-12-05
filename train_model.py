"""
train_model.py
================
Melatih dan mengevaluasi model klasifikasi kelulusan siswa
(Random Forest vs Decision Tree) menggunakan dataset Student Performance UCI.

Jalankan:
    python train_model.py

Output:
    - student-mat.csv  (diunduh otomatis jika belum tersedia)
    - model_uas.pkl    (bundle model, metrik, data bersih, dan feature importance)
"""

from __future__ import annotations

import io
import platform
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------------------------
# Konfigurasi proyek
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "student-mat.csv"
BUNDLE_PATH = BASE_DIR / "model_uas.pkl"

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "Status_Kelulusan"

FEATURES = [
    # Demografis
    "sex",
    "age",
    "address",
    # Keluarga
    "famsize",
    "Pstatus",
    "Medu",
    "Fedu",
    "famsup",
    "famrel",
    # Kebiasaan belajar & sekolah
    "studytime",
    "failures",
    "schoolsup",
    "higher",
    "internet",
    "goout",
    "absences",
]

CATEGORICAL_FEATURES = [
    "sex",
    "address",
    "famsize",
    "Pstatus",
    "famsup",
    "schoolsup",
    "higher",
    "internet",
]

NUMERIC_FEATURES = [feature for feature in FEATURES if feature not in CATEGORICAL_FEATURES]

FEATURE_LABELS = {
    "sex": "Jenis Kelamin",
    "age": "Usia",
    "address": "Alamat Tempat Tinggal",
    "famsize": "Ukuran Keluarga",
    "Pstatus": "Status Orang Tua",
    "Medu": "Pendidikan Ibu",
    "Fedu": "Pendidikan Ayah",
    "famsup": "Dukungan Belajar Keluarga",
    "famrel": "Kualitas Hubungan Keluarga",
    "studytime": "Waktu Belajar Mingguan",
    "failures": "Jumlah Kegagalan Kelas Sebelumnya",
    "schoolsup": "Dukungan Tambahan Sekolah",
    "higher": "Niat Lanjut Kuliah",
    "internet": "Akses Internet di Rumah",
    "goout": "Frekuensi Keluar Bermain",
    "absences": "Jumlah Ketidakhadiran",
}

FEATURE_GROUPS = {
    "sex": "Demografis",
    "age": "Demografis",
    "address": "Demografis",
    "famsize": "Keluarga",
    "Pstatus": "Keluarga",
    "Medu": "Keluarga",
    "Fedu": "Keluarga",
    "famsup": "Keluarga",
    "famrel": "Keluarga",
    "studytime": "Kebiasaan Belajar & Sekolah",
    "failures": "Kebiasaan Belajar & Sekolah",
    "schoolsup": "Kebiasaan Belajar & Sekolah",
    "higher": "Kebiasaan Belajar & Sekolah",
    "internet": "Kebiasaan Belajar & Sekolah",
    "goout": "Kebiasaan Belajar & Sekolah",
    "absences": "Kebiasaan Belajar & Sekolah",
}

GROUP_ORDER = ["Demografis", "Keluarga", "Kebiasaan Belajar & Sekolah"]

REQUIRED_RAW_COLUMNS = set(FEATURES + ["G1", "G2", "G3"])

# Sumber utama: arsip resmi UCI. File di dalamnya berupa ZIP bertingkat.
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"

# Cadangan berupa mirror CSV publik yang mempertahankan format asli UCI (separator ";").
CSV_MIRROR_URLS = [
    "https://raw.githubusercontent.com/arunk13/MSDA-Assignments/master/"
    "IS607Fall2015/Assignment3/student-mat.csv",
    "https://raw.githubusercontent.com/skkoh3/Student_performance_UCI/master/student-mat.csv",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "UAS-DataMining-StudentPerformance/1.0"
    )
}

# Menghindari UnicodeEncodeError saat folder proyek mengandung karakter non-ASCII.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# 1. Memuat dataset otomatis
# ---------------------------------------------------------------------------
def _download_bytes(url: str) -> bytes:
    """Mengunduh konten dari URL dan mengembalikan bytes."""
    response = requests.get(url, timeout=90, headers=HEADERS)
    response.raise_for_status()
    if not response.content:
        raise ValueError("Server mengembalikan respons kosong.")
    return response.content


def _extract_student_mat_from_zip(payload: bytes) -> bytes | None:
    """
    Mencari student-mat.csv di dalam ZIP UCI.

    Arsip UCI saat ini memiliki struktur:
    student_performance.zip -> student.zip -> student-mat.csv
    Fungsi ini juga menangani ZIP bertingkat tersebut.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            names = archive.namelist()

            for name in names:
                if Path(name).name.lower() == "student-mat.csv":
                    return archive.read(name)

            for name in names:
                if name.lower().endswith(".zip"):
                    nested = _extract_student_mat_from_zip(archive.read(name))
                    if nested is not None:
                        return nested
    except (zipfile.BadZipFile, OSError, ValueError):
        return None

    return None


def _read_dataset_bytes(payload: bytes, source: str) -> pd.DataFrame:
    """Membaca CSV dengan separator ';' (UCI) atau ',' (mirror tertentu)."""
    errors: list[str] = []

    for separator in (";", ","):
        try:
            frame = pd.read_csv(io.BytesIO(payload), sep=separator)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"separator '{separator}': {exc}")
            continue

        missing = REQUIRED_RAW_COLUMNS.difference(frame.columns)
        if not missing:
            return frame

        errors.append(
            f"separator '{separator}': kolom tidak lengkap "
            f"(hilang: {', '.join(sorted(missing))})"
        )

    raise ValueError(f"Gagal membaca dataset dari {source}. Detail: {' | '.join(errors)}")


def _load_raw_dataset() -> tuple[pd.DataFrame, str]:
    """
    Urutan pemuatan:
    1. student-mat.csv lokal (jika tersedia).
    2. Arsip resmi UCI.
    3. Mirror GitHub publik sebagai cadangan.
    """
    attempts: list[str] = []

    if DATA_PATH.exists():
        try:
            print(f"[INFO] Membaca dataset lokal: {DATA_PATH.name}")
            payload = DATA_PATH.read_bytes()
            frame = _read_dataset_bytes(payload, DATA_PATH.name)
            return frame, "File lokal student-mat.csv"
        except Exception as exc:  # noqa: BLE001
            attempts.append(f"Lokal: {exc}")
            print(f"[WARN] File lokal tidak dapat digunakan: {exc}")
            print("[INFO] Mencoba mengunduh ulang dari sumber resmi...")

    print("[INFO] Mengunduh dataset Student Performance dari UCI ML Repository...")
    try:
        zip_payload = _download_bytes(UCI_ZIP_URL)
        csv_payload = _extract_student_mat_from_zip(zip_payload)

        if csv_payload is None:
            raise ValueError("student-mat.csv tidak ditemukan di dalam arsip UCI.")

        frame = _read_dataset_bytes(csv_payload, UCI_ZIP_URL)
        DATA_PATH.write_bytes(csv_payload)
        print(f"[INFO] Dataset berhasil disimpan sebagai: {DATA_PATH.name}")
        return frame, "UCI Machine Learning Repository (arsip resmi student-mat.csv)"
    except Exception as exc:  # noqa: BLE001
        attempts.append(f"UCI ZIP: {exc}")
        print(f"[WARN] Unduhan arsip UCI gagal: {exc}")

    for url in CSV_MIRROR_URLS:
        try:
            print(f"[INFO] Mencoba mirror dataset: {url}")
            payload = _download_bytes(url)

            if payload[:2] == b"PK":
                payload = _extract_student_mat_from_zip(payload) or b""

            frame = _read_dataset_bytes(payload, url)
            DATA_PATH.write_bytes(payload)
            print(f"[INFO] Dataset berhasil disimpan sebagai: {DATA_PATH.name}")
            return frame, f"Mirror publik UCI ({url})"
        except Exception as exc:  # noqa: BLE001
            attempts.append(f"{url}: {exc}")

    detail = "\n  - " + "\n  - ".join(attempts)
    raise RuntimeError(
        "Dataset tidak dapat dimuat. Periksa koneksi internet atau letakkan "
        "student-mat.csv secara manual di folder proyek."
        f"\nDetail percobaan:{detail}"
    )


def prepare_dataset(raw_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Membersihkan data dan membentuk target biner Status_Kelulusan.

    Mengembalikan:
    - clean_data: 16 fitur + G3 + target (dipakai untuk analisis dan aplikasi)
    - raw_data  : data asli yang sudah dibersihkan + target
    """
    frame = raw_frame.copy()
    frame.columns = [str(column).strip() for column in frame.columns]

    missing_columns = REQUIRED_RAW_COLUMNS.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            "Dataset tidak memiliki kolom wajib: " + ", ".join(sorted(missing_columns))
        )

    for column in NUMERIC_FEATURES + ["G3"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype("string").str.strip()

    initial_rows = len(frame)
    frame = frame.dropna(subset=FEATURES + ["G3"]).copy()
    cleaned_rows = len(frame)
    if cleaned_rows == 0:
        raise ValueError("Tidak ada baris valid setelah proses pembersihan data.")

    # Target: 1 = Lulus (G3 >= 10), 0 = Tidak Lulus (G3 < 10).
    frame[TARGET] = (frame["G3"] >= 10).astype(int)

    if frame[TARGET].nunique() < 2:
        raise ValueError("Target harus memiliki dua kelas (Lulus dan Tidak Lulus).")

    frame = frame.reset_index(drop=True)

    clean_data = frame[FEATURES + ["G3", TARGET]].copy()
    raw_data = frame.copy()

    dropped_rows = initial_rows - cleaned_rows
    print(
        f"[INFO] Data valid: {cleaned_rows} baris "
        f"(baris dihapus karena nilai kosong: {dropped_rows})."
    )
    print(
        "[INFO] Distribusi target: "
        f"Lulus = {int((clean_data[TARGET] == 1).sum())}, "
        f"Tidak Lulus = {int((clean_data[TARGET] == 0).sum())}."
    )
    return clean_data, raw_data


# ---------------------------------------------------------------------------
# 2. Pipeline, pelatihan, dan evaluasi
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """Encoding kategorikal + teruskan fitur numerik yang sudah ordinal."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_random_forest_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )


def build_decision_tree_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                DecisionTreeClassifier(
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def train_and_tune_models(
    X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[Pipeline, Pipeline, dict[str, dict[str, Any]]]:
    """Melatih kedua model dengan 5-fold stratified cross-validation."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    rf_search = GridSearchCV(
        estimator=build_random_forest_pipeline(),
        param_grid={
            "classifier__max_depth": [4, 6, 8],
            "classifier__min_samples_leaf": [1, 3, 5],
            "classifier__max_features": ["sqrt"],
            "classifier__class_weight": ["balanced"],
        },
        scoring="accuracy",
        cv=cv,
        n_jobs=1,
        refit=True,
        return_train_score=False,
    )

    dt_search = GridSearchCV(
        estimator=build_decision_tree_pipeline(),
        param_grid={
            "classifier__criterion": ["gini", "entropy"],
            "classifier__max_depth": [3, 4, 5, 6],
            "classifier__min_samples_leaf": [3, 5, 8],
            "classifier__class_weight": ["balanced"],
        },
        scoring="accuracy",
        cv=cv,
        n_jobs=1,
        refit=True,
        return_train_score=False,
    )

    print("[INFO] Melatih Random Forest (GridSearchCV, 5-fold CV)...")
    rf_search.fit(X_train, y_train)
    print(f"[INFO] Parameter RF terbaik: {rf_search.best_params_}")
    print(f"[INFO] Rata-rata akurasi CV RF: {rf_search.best_score_:.4f}")

    print("[INFO] Melatih Decision Tree (GridSearchCV, 5-fold CV)...")
    dt_search.fit(X_train, y_train)
    print(f"[INFO] Parameter DT terbaik: {dt_search.best_params_}")
    print(f"[INFO] Rata-rata akurasi CV DT: {dt_search.best_score_:.4f}")

    tuning_info = {
        "Random Forest": {
            "best_params": {
                "n_estimators": 300,
                **{
                    key.replace("classifier__", ""): value
                    for key, value in rf_search.best_params_.items()
                },
            },
            "cv_accuracy": float(rf_search.best_score_),
            "scoring": "accuracy",
            "cv_folds": 5,
        },
        "Decision Tree": {
            "best_params": {
                key.replace("classifier__", ""): value
                for key, value in dt_search.best_params_.items()
            },
            "cv_accuracy": float(dt_search.best_score_),
            "scoring": "accuracy",
            "cv_folds": 5,
        },
    }

    return rf_search.best_estimator_, dt_search.best_estimator_, tuning_info


def evaluate_model(
    name: str, pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, Any]:
    """Menghitung metrik evaluasi pada test set."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "algorithm": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
        "y_pred": y_pred.astype(int).tolist(),
        "y_true": y_test.astype(int).tolist(),
    }
    return metrics


def calculate_feature_importance(rf_pipeline: Pipeline) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Mengembalikan feature importance pada level fitur asli dan level kelompok.

    One-hot encoding menghasilkan beberapa kolom turunan untuk satu fitur asli.
    Kontribusinya dijumlahkan kembali agar mudah diinterpretasikan.
    """
    preprocessor: ColumnTransformer = rf_pipeline.named_steps["preprocessor"]
    classifier: RandomForestClassifier = rf_pipeline.named_steps["classifier"]

    encoded_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    if len(encoded_names) != len(importances):
        raise ValueError("Jumlah nama fitur hasil preprocessing tidak sesuai.")

    rows: list[dict[str, Any]] = []
    for encoded_name, importance in zip(encoded_names, importances, strict=True):
        raw_name = encoded_name.split("__", 1)[-1]
        source_feature = next(
            (
                feature
                for feature in FEATURES
                if raw_name == feature or raw_name.startswith(f"{feature}_")
            ),
            None,
        )
        if source_feature is None:
            raise ValueError(f"Fitur asal tidak dikenali untuk kolom: {encoded_name}")

        rows.append(
            {
                "encoded_feature": encoded_name,
                "feature": source_feature,
                "importance": float(importance),
            }
        )

    transformed_df = pd.DataFrame(rows)

    feature_df = (
        transformed_df.groupby("feature", as_index=False)["importance"]
        .sum()
        .reset_index(drop=True)
    )
    importance_total = float(feature_df["importance"].sum())
    if importance_total <= 0:
        raise ValueError("Total feature importance tidak valid.")

    feature_df["importance"] = feature_df["importance"] / importance_total
    feature_df["importance_pct"] = feature_df["importance"] * 100.0
    feature_df["label"] = feature_df["feature"].map(FEATURE_LABELS)
    feature_df["group"] = feature_df["feature"].map(FEATURE_GROUPS)
    feature_df = feature_df.sort_values("importance", ascending=False).reset_index(drop=True)
    feature_df["rank"] = np.arange(1, len(feature_df) + 1)

    group_df = (
        feature_df.groupby("group", as_index=False)["importance"]
        .sum()
        .reset_index(drop=True)
    )
    group_df["importance"] = group_df["importance"] / float(group_df["importance"].sum())
    group_df["importance_pct"] = group_df["importance"] * 100.0
    group_df["group"] = pd.Categorical(
        group_df["group"], categories=GROUP_ORDER, ordered=True
    )
    group_df = group_df.sort_values("group").reset_index(drop=True)
    group_df["group"] = group_df["group"].astype(str)

    return feature_df, group_df


# ---------------------------------------------------------------------------
# 3. Menyusun dan menyimpan bundle
# ---------------------------------------------------------------------------
def build_bundle(
    clean_data: pd.DataFrame,
    raw_data: pd.DataFrame,
    data_source: str,
    rf_pipeline: Pipeline,
    dt_pipeline: Pipeline,
    metrics: dict[str, dict[str, Any]],
    feature_importance: pd.DataFrame,
    group_importance: pd.DataFrame,
    tuning_info: dict[str, dict[str, Any]],
    train_size: int,
    test_size: int,
) -> dict[str, Any]:
    class_counts = {
        int(label): int(count)
        for label, count in clean_data[TARGET].value_counts().sort_index().items()
    }
    class_percentages = {
        int(label): float(count / len(clean_data))
        for label, count in clean_data[TARGET].value_counts().sort_index().items()
    }

    return {
        "bundle_version": 1,
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "project": {
            "title": (
                "Klasifikasi Kelulusan Siswa Berdasarkan Faktor Demografis, "
                "Keluarga, dan Kebiasaan Belajar Menggunakan Random Forest"
            ),
            "subtitle": (
                "Perbandingan dengan Algoritma Decision Tree pada Dataset "
                "Student Performance"
            ),
            "course": "UAS Data Mining / Machine Learning",
        },
        "dataset": {
            "name": "Student Performance (student-mat.csv)",
            "source": data_source,
            "uci_url": "https://archive.ics.uci.edu/dataset/320/student+performance",
            "doi": "https://doi.org/10.24432/C5TG7T",
            "citation": (
                "Cortez, P., & Silva, A. M. G. (2008). Using Data Mining to Predict "
                "Secondary School Student Performance. Proceedings of the 5th "
                "FUture BUsiness TEChnology Conference (FUBUTEC 2008), 5-12."
            ),
            "n_samples": int(len(clean_data)),
            "n_features": len(FEATURES),
            "features": FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "numeric_features": NUMERIC_FEATURES,
            "feature_labels": FEATURE_LABELS,
            "feature_groups": FEATURE_GROUPS,
            "group_order": GROUP_ORDER,
            "target": TARGET,
            "target_definition": {
                "1": "Lulus (G3 >= 10)",
                "0": "Tidak Lulus (G3 < 10)",
            },
            "excluded_columns": ["G1", "G2", "G3"],
            "class_counts": class_counts,
            "class_percentages": class_percentages,
            "range_info": {
                "age_min": int(clean_data["age"].min()),
                "age_max": int(clean_data["age"].max()),
                "absences_max": int(clean_data["absences"].max()),
            },
        },
        "training": {
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "train_samples": train_size,
            "test_samples": test_size,
            "stratified_split": True,
            "tuning": tuning_info,
            "software_versions": {
                "python": platform.python_version(),
                "scikit_learn": sklearn.__version__,
                "pandas": pd.__version__,
            },
        },
        "models": {
            "Random Forest": rf_pipeline,
            "Decision Tree": dt_pipeline,
        },
        "metrics": metrics,
        "feature_importance": feature_importance,
        "group_importance": group_importance,
        "clean_data": clean_data,
        "raw_data": raw_data,
    }


def print_results(metrics: dict[str, dict[str, Any]], feature_df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("HASIL EVALUASI PADA DATA UJI (20%)")
    print("=" * 70)
    print(
        f"{'Model':<20} {'Accuracy':>10} {'Precision':>11} "
        f"{'Recall':>9} {'F1-Score':>10}"
    )
    print("-" * 70)
    for name, result in metrics.items():
        print(
            f"{name:<20} {result['accuracy']:>10.4f} "
            f"{result['precision']:>11.4f} {result['recall']:>9.4f} "
            f"{result['f1_score']:>10.4f}"
        )
        print(f"{'Confusion matrix':<20} {result['confusion_matrix']}")
    print("=" * 70)
    print("\nPERINGKAT FITUR PALING BERPENGARUH (RANDOM FOREST)")
    print("-" * 70)
    for _, row in feature_df.head(10).iterrows():
        print(
            f"{int(row['rank']):>2}. {row['label']:<38} "
            f"{row['importance_pct']:>6.2f}%  [{row['group']}]"
        )
    print("=" * 70)


def main() -> None:
    print("=" * 70)
    print("UAS DATA MINING - KLASIFIKASI KELULUSAN SISWA")
    print("Random Forest vs Decision Tree | Dataset Student Performance UCI")
    print("=" * 70)

    raw_frame, data_source = _load_raw_dataset()
    clean_data, raw_data = prepare_dataset(raw_frame)

    X = clean_data[FEATURES].copy()
    y = clean_data[TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(
        f"[INFO] Pembagian data: {len(X_train)} training dan "
        f"{len(X_test)} testing (80/20, stratified, random_state={RANDOM_STATE})."
    )

    rf_pipeline, dt_pipeline, tuning_info = train_and_tune_models(X_train, y_train)

    metrics = {
        "Random Forest": evaluate_model(
            "Random Forest", rf_pipeline, X_test, y_test
        ),
        "Decision Tree": evaluate_model(
            "Decision Tree", dt_pipeline, X_test, y_test
        ),
    }

    feature_importance, group_importance = calculate_feature_importance(rf_pipeline)

    bundle = build_bundle(
        clean_data=clean_data,
        raw_data=raw_data,
        data_source=data_source,
        rf_pipeline=rf_pipeline,
        dt_pipeline=dt_pipeline,
        metrics=metrics,
        feature_importance=feature_importance,
        group_importance=group_importance,
        tuning_info=tuning_info,
        train_size=len(X_train),
        test_size=len(X_test),
    )

    joblib.dump(bundle, BUNDLE_PATH, compress=3)
    print_results(metrics, feature_importance)

    print(f"\n[INFO] Bundle model berhasil disimpan sebagai: {BUNDLE_PATH.name}")
    print("[INFO] Jalankan aplikasi Streamlit dengan perintah:")
    print("       streamlit run app.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
