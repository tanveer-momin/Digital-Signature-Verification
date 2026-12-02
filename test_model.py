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

from sklearn.metrics import accuracy_score



DATASET_CSV = "./dataset/signatures.csv"

IMAGE_SIZE = (64, 64)

THRESHOLD = 70.0



def extract_features(image_path):

    img = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        raise ValueError(
            f"Unable to read image: {image_path}"
        )

    img = cv2.resize(
        img,
        IMAGE_SIZE
    )

    features = hog(
        img,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return np.asarray(
        features,
        dtype=np.float32
    )




def load_dataset():

    if not os.path.exists(DATASET_CSV):
        raise FileNotFoundError(
            f"Dataset file not found: {DATASET_CSV}"
        )

    df = pd.read_csv(DATASET_CSV)

    X = []
    y = []

    for _, row in df.iterrows():

        image_path = str(row["image_path"])

        # Convert dataset relative paths correctly
        if not os.path.isabs(image_path):
            image_path = os.path.normpath(image_path)

        if not os.path.exists(image_path):

            # Try relative to project directory
            image_path = os.path.join(
                ".",
                image_path
            )

        if not os.path.exists(image_path):
            continue

        try:

            features = extract_features(
                image_path
            )

            X.append(features)
            y.append(int(row["label"]))

        except Exception:
            continue

    if len(X) == 0:
        raise RuntimeError(
            "No valid signature images were found."
        )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y)
    )




def train_models():

    print("=" * 65)
    print("DIGITAL SIGNATURE VERIFICATION")
    print("=" * 65)

    print("\nLoading dataset...")

    X, y = load_dataset()

    print(
        f"Images loaded: {len(X)}"
    )

    print(
        f"Feature shape: {X.shape}"
    )

   

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train
    )

    X_test_scaled = scaler.transform(
        X_test
    )

    
    max_components = min(
        128,
        X_train_scaled.shape[0],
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

   

    print("\nTraining SVM...")

    svm_model = SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        probability=True,
        random_state=42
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
        f"SVM Accuracy: {svm_accuracy * 100:.2f}%"
    )

    

    print("\nTraining Random Forest...")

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
        f"Random Forest Accuracy: "
        f"{rf_accuracy * 100:.2f}%"
    )



    print("\nTraining KNN...")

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
        f"KNN Accuracy: {knn_accuracy * 100:.2f}%"
    )

    

    os.makedirs(
        "./models",
        exist_ok=True
    )

    joblib.dump(
        svm_model,
        "./models/svm_model.pkl"
    )

    joblib.dump(
        rf_model,
        "./models/random_forest_model.pkl"
    )

    joblib.dump(
        knn_model,
        "./models/knn_model.pkl"
    )

    joblib.dump(
        scaler,
        "./models/scaler.pkl"
    )

    joblib.dump(
        pca,
        "./models/pca.pkl"
    )

    print("\nModels trained and saved successfully.")

    return {
        "svm": svm_model,
        "random_forest": rf_model,
        "knn": knn_model,
        "scaler": scaler,
        "pca": pca
    }



if __name__ == "__main__":

    train_models()