# DIGITAL SIGNATURE VERIFICATION USING MACHINE LEARNING

## 1. Project Overview

Digital Signature Verification Using Machine Learning is a project designed to identify whether a handwritten signature is genuine or forged.

The system uses image processing techniques to analyse signature images and machine learning algorithms to study signature patterns and perform classification. It aims to reduce the manual effort involved in signature verification and support the identification of suspicious signatures.

The project includes a machine learning training and evaluation pipeline and a Flask-based web application for signature image comparison and displaying verification results.

## 2. Project Objectives

* To develop an automated handwritten signature verification system.
* To identify differences between genuine and forged signatures.
* To apply image preprocessing techniques to improve image quality.
* To extract meaningful features from signature images.
* To implement and compare different machine learning algorithms.
* To provide a simple interface for uploading and comparing signatures.

## 3. Technologies and Tools Used

The following technologies and libraries are used in the project:

| Technology   | Purpose                           |
| ------------ | --------------------------------- |
| Python       | Main programming language         |
| Flask        | Web application framework         |
| OpenCV       | Image processing                  |
| Scikit-learn | Machine learning algorithms       |
| NumPy        | Numerical computations            |
| Pandas       | Dataset handling                  |
| Scikit-image | Image feature extraction          |
| Joblib       | Saving and loading trained models |
| HTML         | Web page structure                |
| CSS          | Web page styling                  |
| JavaScript   | Frontend interactions             |

## 4. Machine Learning Algorithms

The project includes the following machine learning algorithms:

**1. Support Vector Machine (SVM)**

SVM is used to classify signature data by finding an effective decision boundary between different classes.

**2. K-Nearest Neighbors (KNN)**

KNN classifies an input based on the nearest data points and their majority class.

**3. Random Forest**

Random Forest uses multiple decision trees and combines their predictions to perform classification.

These algorithms are evaluated to compare their classification performance.

## 5. Image Processing and Feature Extraction

Image preprocessing prepares signature images for further analysis.

The preprocessing techniques described in the project include:

* Grayscale conversion
* Noise reduction
* Image thresholding
* Resizing and normalization

Feature extraction converts signature characteristics into numerical information.

The project considers structural, edge, texture and statistical features to represent signature patterns.

## 6. Project Folder Structure

The project contains the following main files and directories:

* `app.py` – Main Flask application.
* `train_model.py` – Machine learning model training.
* `test_model.py` – Model testing and evaluation.
* `prepare_dataset.py` – Dataset preparation.
* `dataset/` – Signature dataset files.
* `models/` – Model-related files.
* `templates/` – HTML templates.
* `static/` – CSS and other static resources.
* `uploads/` – Uploaded signature images.
* `.pkl` files – Saved machine learning models and supporting objects.
* `README.md` – Project documentation.

## 7. Installation Requirements

Before running the project, install:

* Python 3.x
* Visual Studio Code or another Python IDE
* Required Python libraries

Open the project folder in the terminal and install the dependencies:

```bash
pip install flask opencv-python numpy pandas scikit-learn scikit-image joblib
```

## 8. How to Run the Application

Follow these steps to run the project:

**Step 1:** Open the project folder in Visual Studio Code.

**Step 2:** Open the integrated terminal.

**Step 3:** Install the required Python libraries using the installation command.

**Step 4:** Start the Flask application:

```bash
python app.py
```

**Step 5:** Open the local URL displayed in the terminal in your web browser.

**Step 6:** Upload the reference and questioned signature images and view the verification result.

## 9. System Workflow

The general workflow of the project is:

1. Collect signature images from the dataset.
2. Preprocess the images.
3. Extract relevant signature features.
4. Train and evaluate machine learning algorithms.
5. Compare the performance of the algorithms.
6. Upload signature images through the demonstration application.
7. Display the verification result.

**Note:** The machine learning training and evaluation pipeline is separate from the current demonstration application's image-similarity-based comparison method.

## 10. Applications

The proposed system can be useful in:

* Banking and financial document verification.
* Legal document authentication.
* Government document verification.
* Healthcare consent documentation.
* Educational document verification.

## 11. Limitations

* The system focuses on offline handwritten signature images.
* Performance depends on the quality of input images.
* Highly skilled forgeries can be difficult to identify.
* Larger and more diverse datasets may improve generalization.
* Further integration and testing are required for practical deployment.

## 12. Future Scope

Future improvements may include larger datasets, improved feature extraction, better classification performance, direct integration of trained machine learning models into the web application, online signature verification and secure data storage.

## 13. Conclusion

The Digital Signature Verification Using Machine Learning project demonstrates the use of image processing and traditional machine learning techniques for handwritten signature analysis.

The project explores SVM, KNN and Random Forest algorithms for classification and provides a web-based demonstration interface for signature comparison. It serves as a foundation for developing more reliable and advanced signature verification applications.

---

**Project Domain:** Machine Learning and Image Processing

**Project Type:** Major Project

**Programming Language:** Python
