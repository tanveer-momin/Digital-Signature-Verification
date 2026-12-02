import os
import cv2
import uuid
import numpy as np
import joblib

from skimage.feature import hog
from datetime import datetime
from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    session,
    redirect,
    url_for,
    send_from_directory
)
from werkzeug.utils import secure_filename




BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
TEMPLATES_FOLDER = os.path.join(BASE_DIR, "templates")
STATIC_FOLDER = os.path.join(BASE_DIR, "static")



app = Flask(
    __name__,
    template_folder=TEMPLATES_FOLDER,
    static_folder=STATIC_FOLDER
)


app.secret_key = "digital-signature-verification-project-2026"

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER




ALLOWED_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg",
    "bmp"
}

THRESHOLD = 70.0



MODEL_FOLDER = os.path.join(BASE_DIR, "models")

SVM_MODEL_PATH = os.path.join(MODEL_FOLDER, "svm_model.pkl")
RF_MODEL_PATH = os.path.join(MODEL_FOLDER, "random_forest_model.pkl")
KNN_MODEL_PATH = os.path.join(MODEL_FOLDER, "knn_model.pkl")
SCALER_PATH = os.path.join(MODEL_FOLDER, "scaler.pkl")
PCA_PATH = os.path.join(MODEL_FOLDER, "pca.pkl")




try:
    svm_model = joblib.load(SVM_MODEL_PATH)
    rf_model = joblib.load(RF_MODEL_PATH)
    knn_model = joblib.load(KNN_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    pca = joblib.load(PCA_PATH)

    ML_MODELS_LOADED = True

    print("\nML MODELS LOADED SUCCESSFULLY")
    print("SVM: Ready")
    print("Random Forest: Ready")
    print("KNN: Ready")
    print("Scaler: Ready")
    print("PCA: Ready")

except Exception as e:
    ML_MODELS_LOADED = False

    svm_model = None
    rf_model = None
    knn_model = None
    scaler = None
    pca = None

    print("\nWARNING: ML MODELS COULD NOT BE LOADED")
    print("Reason:", e)




os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(TEMPLATES_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)



def allowed_file(filename):

    return (
        filename
        and "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )



def load_image(path):

    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError("Unable to read the uploaded image.")

    if image.size == 0:
        raise ValueError("The uploaded image is empty.")

    return image



def extract_signature(image):

   
    image = cv2.normalize(
        image,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

   
    blurred = cv2.GaussianBlur(
        image,
        (3, 3),
        0
    )

   
    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    
    kernel = np.ones(
        (2, 2),
        np.uint8
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

   
    points = cv2.findNonZero(binary)

    if points is None:
        raise ValueError(
            "No signature was detected in the image."
        )

    
    x, y, w, h = cv2.boundingRect(points)

    # Add small margin
    margin_x = max(
        5,
        int(w * 0.05)
    )

    margin_y = max(
        5,
        int(h * 0.05)
    )

    x1 = max(
        0,
        x - margin_x
    )

    y1 = max(
        0,
        y - margin_y
    )

    x2 = min(
        binary.shape[1],
        x + w + margin_x
    )

    y2 = min(
        binary.shape[0],
        y + h + margin_y
    )

    cropped = binary[
        y1:y2,
        x1:x2
    ]

    if cropped.size == 0:
        raise ValueError(
            "Unable to extract the signature."
        )

    return cropped




def normalize_signature(signature):

    canvas_width = 256
    canvas_height = 160

    canvas = np.zeros(
        (
            canvas_height,
            canvas_width
        ),
        dtype=np.uint8
    )

    height, width = signature.shape

    if height == 0 or width == 0:
        raise ValueError(
            "Invalid signature dimensions."
        )

    scale_x = (
        canvas_width * 0.90
    ) / width

    scale_y = (
        canvas_height * 0.90
    ) / height

    scale = min(
        scale_x,
        scale_y
    )

    new_width = max(
        1,
        int(width * scale)
    )

    new_height = max(
        1,
        int(height * scale)
    )

    resized = cv2.resize(
        signature,
        (
            new_width,
            new_height
        ),
        interpolation=cv2.INTER_AREA
    )

    start_x = (
        canvas_width - new_width
    ) // 2

    start_y = (
        canvas_height - new_height
    ) // 2

    canvas[
        start_y:start_y + new_height,
        start_x:start_x + new_width
    ] = resized

    return canvas




def pixel_similarity(
    reference,
    questioned
):

    ref = (
        reference > 0
    ).astype(np.float32)

    qry = (
        questioned > 0
    ).astype(np.float32)

    intersection = np.sum(
        np.minimum(ref, qry)
    )

    union = np.sum(
        np.maximum(ref, qry)
    )

    if union == 0:
        return 0.0

    return float(
        (intersection / union) * 100.0
    )




def shape_similarity(
    reference,
    questioned
):

    reference_contours, _ = cv2.findContours(
        reference,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    questioned_contours, _ = cv2.findContours(
        questioned,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if (
        not reference_contours
        or not questioned_contours
    ):
        return 0.0

    reference_contour = max(
        reference_contours,
        key=cv2.contourArea
    )

    questioned_contour = max(
        questioned_contours,
        key=cv2.contourArea
    )

    reference_hu = cv2.HuMoments(
        cv2.moments(reference_contour)
    ).flatten()

    questioned_hu = cv2.HuMoments(
        cv2.moments(questioned_contour)
    ).flatten()

    reference_hu = (
        -np.sign(reference_hu)
        * np.log10(
            np.abs(reference_hu)
            + 1e-12
        )
    )

    questioned_hu = (
        -np.sign(questioned_hu)
        * np.log10(
            np.abs(questioned_hu)
            + 1e-12
        )
    )

    distance = np.mean(
        np.abs(
            reference_hu
            - questioned_hu
        )
    )

    similarity = (
        100.0
        / (1.0 + distance)
    )

    return float(
        max(
            0.0,
            min(100.0, similarity)
        )
    )



def structural_similarity(
    reference,
    questioned
):

    reference_edges = cv2.Canny(
        reference,
        50,
        150
    )

    questioned_edges = cv2.Canny(
        questioned,
        50,
        150
    )

    reference_edges = (
        reference_edges > 0
    ).astype(np.float32)

    questioned_edges = (
        questioned_edges > 0
    ).astype(np.float32)

    intersection = np.sum(
        np.minimum(
            reference_edges,
            questioned_edges
        )
    )

    union = np.sum(
        np.maximum(
            reference_edges,
            questioned_edges
        )
    )

    if union == 0:
        return 0.0

    return float(
        (intersection / union) * 100.0
    )



def validate_signature_quality(
    image
):

    if image is None:
        return False

    if image.size == 0:
        return False

    height, width = image.shape

    if height < 30 or width < 30:
        return False

   
    standard_deviation = np.std(image)

    if standard_deviation < 5:
        return False

    return True




def calculate_similarity(
    reference_path,
    questioned_path
):

    reference_image = load_image(
        reference_path
    )

    questioned_image = load_image(
        questioned_path
    )

   
    if not validate_signature_quality(
        reference_image
    ):
        raise ValueError(
            "Reference image does not contain a valid signature."
        )

    if not validate_signature_quality(
        questioned_image
    ):
        raise ValueError(
            "Questioned image does not contain a valid signature."
        )

    
    reference_signature = extract_signature(
        reference_image
    )

    questioned_signature = extract_signature(
        questioned_image
    )

   
    reference_normalized = normalize_signature(
        reference_signature
    )

    questioned_normalized = normalize_signature(
        questioned_signature
    )

    
    pixel_score = pixel_similarity(
        reference_normalized,
        questioned_normalized
    )

    shape_score = shape_similarity(
        reference_normalized,
        questioned_normalized
    )

    structural_score = structural_similarity(
        reference_normalized,
        questioned_normalized
    )

    
    similarity = (
        pixel_score * 0.50
        + shape_score * 0.20
        + structural_score * 0.30
    )

   
    if (
        reference_image.shape
        == questioned_image.shape
        and np.array_equal(
            reference_image,
            questioned_image
        )
    ):
        similarity = 100.0

    similarity = max(
        0.0,
        min(100.0, similarity)
    )

    return {
        "similarity": float(similarity),
        "pixel_score": float(pixel_score),
        "shape_score": float(shape_score),
        "structural_score": float(structural_score)
    }




def extract_ml_features(image_path):
    """
    Extract HOG features using the same configuration
    used during model training.
    """

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise ValueError(f"Unable to read image: {image_path}")

    
    img = cv2.resize(img, (64, 64))

    
    features = hog(
        img,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return np.asarray(features, dtype=np.float32)


# ==============================
# ML MODEL ANALYSIS
# ==============================

def run_ml_analysis(image_path):

    if not ML_MODELS_LOADED:
        return {
            "available": False,
            "message": "ML models are not available."
        }

    try:

        # Extract HOG features
        features = extract_ml_features(image_path)

        # Convert to 2D array
        features = features.reshape(1, -1)

        # Apply the same scaler used during training
        scaled_features = scaler.transform(features)

        # Apply the same PCA used during training
        pca_features = pca.transform(scaled_features)

        # Predictions
        svm_prediction = int(svm_model.predict(pca_features)[0])
        rf_prediction = int(rf_model.predict(pca_features)[0])
        knn_prediction = int(knn_model.predict(pca_features)[0])

        return {
            "available": True,
            "svm": svm_prediction,
            "random_forest": rf_prediction,
            "knn": knn_prediction
        }

    except Exception as e:

        return {
            "available": False,
            "message": str(e)
        }


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ============================================================
# VERIFICATION PAGE
# ============================================================

@app.route("/verify", methods=["GET"])
def verify_page():

    return render_template(
        "index.html"
    )


# ============================================================
# VERIFICATION PROCESS
# ============================================================

@app.route(
    "/verify",
    methods=["POST"]
)
def verify_signature():

    try:

        # ----------------------------------------------------
        # IMPORTANT:
        # BOTH FILES ARE REQUIRED ON SERVER SIDE TOO
        # ----------------------------------------------------

        reference_file = request.files.get(
            "reference"
        )

        questioned_file = request.files.get(
            "questioned"
        )

        if (
            reference_file is None
            or questioned_file is None
        ):

            return jsonify({
                "success": False,
                "error": (
                    "Please select both "
                    "signature images."
                )
            }), 400

        if (
            reference_file.filename == ""
            or questioned_file.filename == ""
        ):

            return jsonify({
                "success": False,
                "error": (
                    "Please select both "
                    "signature images."
                )
            }), 400

        # Validate extensions
        if not allowed_file(
            reference_file.filename
        ):

            return jsonify({
                "success": False,
                "error": (
                    "Invalid reference image format."
                )
            }), 400

        if not allowed_file(
            questioned_file.filename
        ):

            return jsonify({
                "success": False,
                "error": (
                    "Invalid questioned image format."
                )
            }), 400

        # ----------------------------------------------------
        # UNIQUE FILE NAMES
        # ----------------------------------------------------

        verification_id = (
            "SIG-"
            + datetime.now().strftime(
                "%Y%m%d"
            )
            + "-"
            + uuid.uuid4().hex[:6].upper()
        )

        reference_filename = (
            verification_id
            + "_reference_"
            + secure_filename(
                reference_file.filename
            )
        )

        questioned_filename = (
            verification_id
            + "_questioned_"
            + secure_filename(
                questioned_file.filename
            )
        )

        reference_path = os.path.join(
            UPLOAD_FOLDER,
            reference_filename
        )

        questioned_path = os.path.join(
            UPLOAD_FOLDER,
            questioned_filename
        )

        # Save files
        reference_file.save(
            reference_path
        )

        questioned_file.save(
            questioned_path
        )

        # ----------------------------------------------------
        # CALCULATE RESULT
        # ----------------------------------------------------

        scores = calculate_similarity(
                reference_path,
                questioned_path
        )


        similarity = scores[
             "similarity"
        ]

        verified = (
            similarity >= THRESHOLD
        )

        if verified:

            prediction = "GENUINE"

            message = (
                "The questioned signature "
                "shows sufficient similarity "
                "to the reference signature."
            )

        else:

            prediction = "FORGED"

            message = (
                "The questioned signature "
                "does not show sufficient "
                "similarity to the reference signature."
            )

        # ----------------------------------------------------
        # DECISION MARGIN
        # ----------------------------------------------------

        decision_margin = abs(
            similarity - THRESHOLD
        )

        # ----------------------------------------------------
        # CURRENT TIME
        # ----------------------------------------------------

        verification_time = (
            datetime.now().strftime(
                "%d %b %Y, %I:%M %p"
            )
        )

        # ----------------------------------------------------
        # STORE RESULT IN SESSION
        # ----------------------------------------------------

        result = {

            "verification_id":
                verification_id,

            "verification_time":
                verification_time,

            "similarity":
                round(similarity, 2),

            "threshold":
                THRESHOLD,

            "decision_margin":
                round(
                    decision_margin,
                    2
                ),

            "prediction":
                prediction,

            "verified":
                verified,

            "message":
                message,

            "reference_filename":
                reference_filename,

            "questioned_filename":
                questioned_filename,

            "pixel_score":
                round(
                    scores["pixel_score"],
                    2
                ),

            "shape_score":
                round(
                    scores["shape_score"],
                    2
                ),

            "structural_score":
                round(
                    scores["structural_score"],
                    2
                )
        }

        session[
            "verification_result"
        ] = result

       

        return jsonify({

            "success": True,

            "redirect":
                url_for(
                    "result_page"
                )

        })

    except ValueError as error:

        print(
            "Verification validation error:",
            repr(error)
        )

        return jsonify({

            "success": False,

            "error": str(error)

        }), 400

    except Exception as error:

        print(
            "Verification error:",
            repr(error)
        )

        return jsonify({

            "success": False,

            "error": (
                "Unable to process "
                "the signature images."
            )

        }), 500



@app.route("/result")
def result_page():

    result = session.get(
        "verification_result"
    )

    if not result:

        return redirect(
            url_for("home")
        )

    return render_template(
        "verification_report.html",
        result=result
    )



@app.route(
    "/uploads/<path:filename>"
)
def uploaded_file(filename):

    return send_from_directory(
        UPLOAD_FOLDER,
        filename
    )



@app.route("/clear")
def clear_result():

    session.pop(
        "verification_result",
        None
    )

    return redirect(
        url_for("home")
    )


# 
# 

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({

        "success": False,

        "error":
            "File size is too large. "
            "Maximum allowed size is 10 MB."

    }), 413




if __name__ == "__main__":

    print("=" * 65)
    print(
        "DIGITAL SIGNATURE VERIFICATION SYSTEM"
    )
    print("=" * 65)

    print(
        "Verification threshold:",
        THRESHOLD
    )

    print(
        "Templates folder:",
        TEMPLATES_FOLDER
    )

    print(
        "Verification report:",
        os.path.join(
            TEMPLATES_FOLDER,
            "verification_report.html"
        )
    )

    print(
        "Open:",
        "http://127.0.0.1:5000"
    )

    print("=" * 65)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )