import os
import cv2
import joblib
import numpy as np
import pandas as pd

from skimage.feature import hog

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score, classification_report




print("=" * 70)
print("DIGITAL SIGNATURE VERIFICATION - MODEL TRAINING")
print("=" * 70)




BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_FILE = os.path.join(
    BASE_DIR,
    "dataset",
    "signatures.csv"
)

MODEL_DIR = BASE_DIR

print("\nDataset:")
print(DATASET_FILE)



if not os.path.exists(DATASET_FILE):
    raise FileNotFoundError(
        f"\nDataset not found:\n{DATASET_FILE}\n"
        "Make sure dataset/signatures.csv exists."
    )


df = pd.read_csv(DATASET_FILE)

print("\nDataset loaded successfully.")
print("Total rows:", len(df))

print("\nDataset columns:")
print(df.columns.tolist())



print("\n" + "=" * 70)
print("EXTRACTING HOG FEATURES")
print("=" * 70)

X = []
y = []

processed = 0
skipped = 0

for _, row in df.iterrows():

    image_path = str(row["image_path"])

   

    if not os.path.isabs(image_path):
        image_path = os.path.join(
            BASE_DIR,
            image_path
        )

    image_path = os.path.normpath(image_path)

    

    img = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        skipped += 1
        continue

    
    img = cv2.resize(
        img,
        (64, 64)
    )

    
    features = hog(
        img,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    X.append(features)

    y.append(int(row["label"]))

    processed += 1

    if processed % 1000 == 0:
        print("Processed:", processed)




X = np.asarray(
    X,
    dtype=np.float32
)

y = np.asarray(
    y,
    dtype=np.int32
)


print("\nFeature extraction completed.")

print("Valid images :", len(X))
print("Skipped      :", skipped)
print("Feature shape:", X.shape)

print("\nClass distribution:")

unique_classes, class_counts = np.unique(
    y,
    return_counts=True
)

for cls, count in zip(
    unique_classes,
    class_counts
):
    print(
        f"Class {cls}: {count} samples"
    )




if len(X) < 2:
    raise ValueError(
        "Not enough valid images were found."
    )

if len(unique_classes) < 2:
    raise ValueError(
        "Dataset must contain at least two classes."
    )




print("\n" + "=" * 70)
print("TRAIN / TEST SPLIT")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples :", len(X_test))



print("\n" + "=" * 70)
print("FEATURE SCALING")
print("=" * 70)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

X_test_scaled = scaler.transform(
    X_test
)

print("Scaling completed.")


print("\n" + "=" * 70)
print("PCA DIMENSION REDUCTION")
print("=" * 70)


max_components = min(
    128,
    X_train_scaled.shape[0] - 1,
    X_train_scaled.shape[1]
)

pca = PCA(
    n_components=max_components,
    random_state=42
)

X_train_pca = pca.fit_transform(
    X_train_scaled
)

X_test_pca = pca.transform(
    X_test_scaled
)

print(
    "Original feature count:",
    X_train_scaled.shape[1]
)

print(
    "Reduced feature count :",
    X_train_pca.shape[1]
)

print(
    "Explained variance    : {:.2f}%".format(
        pca.explained_variance_ratio_.sum() * 100
    )
)




print("\n" + "=" * 70)
print("1. TRAINING SVM")
print("=" * 70)

svm_model = SVC(
    kernel="rbf",
    C=10,
    gamma="scale"
)

svm_model.fit(
    X_train_pca,
    y_train
)

svm_pred = svm_model.predict(
    X_test_pca
)

svm_accuracy = accuracy_score(
    y_test,
    svm_pred
)

print(
    "\nSVM Accuracy: {:.2f}%".format(
        svm_accuracy * 100
    )
)

print("\nSVM Classification Report:")
print(
    classification_report(
        y_test,
        svm_pred,
        digits=2,
        zero_division=0
    )
)




print("\n" + "=" * 70)
print("2. TRAINING RANDOM FOREST")
print("=" * 70)

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=25,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(
    X_train_pca,
    y_train
)

rf_pred = rf_model.predict(
    X_test_pca
)

rf_accuracy = accuracy_score(
    y_test,
    rf_pred
)

print(
    "\nRandom Forest Accuracy: {:.2f}%".format(
        rf_accuracy * 100
    )
)

print("\nRandom Forest Classification Report:")
print(
    classification_report(
        y_test,
        rf_pred,
        digits=2,
        zero_division=0
    )
)



print("\n" + "=" * 70)
print("3. TRAINING KNN")
print("=" * 70)

knn_model = KNeighborsClassifier(
    n_neighbors=5,
    weights="distance",
    n_jobs=-1
)

knn_model.fit(
    X_train_pca,
    y_train
)

knn_pred = knn_model.predict(
    X_test_pca
)

knn_accuracy = accuracy_score(
    y_test,
    knn_pred
)

print(
    "\nKNN Accuracy: {:.2f}%".format(
        knn_accuracy * 100
    )
)

print("\nKNN Classification Report:")
print(
    classification_report(
        y_test,
        knn_pred,
        digits=2,
        zero_division=0
    )
)




print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

results = {
    "SVM": svm_accuracy,
    "Random Forest": rf_accuracy,
    "KNN": knn_accuracy
}

for model_name, accuracy in results.items():

    print(
        f"{model_name:<18}: {accuracy * 100:.2f}%"
    )



best_model_name = max(
    results,
    key=results.get
)

best_accuracy = results[
    best_model_name
]

if best_model_name == "SVM":

    best_model = svm_model

elif best_model_name == "Random Forest":

    best_model = rf_model

else:

    best_model = knn_model


print("\n" + "=" * 70)
print("BEST MODEL")
print("=" * 70)

print(
    "Best model   :",
    best_model_name
)

print(
    "Best accuracy: {:.2f}%".format(
        best_accuracy * 100
    )
)



print("\n" + "=" * 70)
print("SAVING TRAINED MODELS")
print("=" * 70)




joblib.dump(
    svm_model,
    os.path.join(
        MODEL_DIR,
        "svm_model.pkl"
    )
)

joblib.dump(
    rf_model,
    os.path.join(
        MODEL_DIR,
        "random_forest_model.pkl"
    )
)

joblib.dump(
    knn_model,
    os.path.join(
        MODEL_DIR,
        "knn_model.pkl"
    )
)

joblib.dump(
    scaler,
    os.path.join(
        MODEL_DIR,
        "scaler.pkl"
    )
)

joblib.dump(
    pca,
    os.path.join(
        MODEL_DIR,
        "pca.pkl"
    )
)


joblib.dump(
    best_model,
    os.path.join(
        MODEL_DIR,
        "best_model.pkl"
    )
)
 





model_info = {
    "best_model": best_model_name,
    "best_accuracy": float(best_accuracy),
    "svm_accuracy": float(svm_accuracy),
    "random_forest_accuracy": float(rf_accuracy),
    "knn_accuracy": float(knn_accuracy),
    "image_size": [64, 64],
    "hog_orientations": 9,
    "pixels_per_cell": [4, 4],
    "cells_per_block": [2, 2],
    "pca_components": int(max_components)
}

joblib.dump(
    model_info,
    os.path.join(
        MODEL_DIR,
        "model_info.pkl"
    )
)



print("\n" + "=" * 70)
print("VERIFYING SAVED FILES")
print("=" * 70)

saved_files = [
    "svm_model.pkl",
    "random_forest_model.pkl",
    "knn_model.pkl",
    "best_model.pkl",
    "scaler.pkl",
    "pca.pkl",
    "model_info.pkl"
]

for filename in saved_files:

    filepath = os.path.join(
        MODEL_DIR,
        filename
    )

    if os.path.exists(filepath):

        size = os.path.getsize(filepath)

        print(
            f"✓ {filename:<30} {size:,} bytes"
        )

    else:

        print(
            f"✗ {filename:<30} NOT FOUND"
        )




print("\n" + "=" * 70)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nModels saved in:")

print(
    MODEL_DIR
)

print("\nBest model:")

print(
    best_model_name
)

print(
    "Accuracy: {:.2f}%".format(
        best_accuracy * 100
    )
)

print("\nIMPORTANT:")
print(
    "Use joblib.load() in app.py to load these models."
)

print("=" * 70)