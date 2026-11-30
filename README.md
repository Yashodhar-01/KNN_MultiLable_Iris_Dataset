# 🌸 Iris Flower Multiclass Classification Using KNN & Flask

<p align="center">
  <b>Vihara Tech | Machine Learning | Data Science | Artificial Intelligence</b>
</p>

<p align="center">
  A Machine Learning Web Application that predicts Iris flower species using the K-Nearest Neighbors (KNN) classification algorithm and Flask.
</p>

---

## 📌 Project Overview

The **Iris Flower Classification System** is a Machine Learning-based web application developed to classify Iris flowers into three different species based on their physical measurements.

The application uses the **K-Nearest Neighbors (KNN)** algorithm to predict the species of an Iris flower using four numerical input features.

Users can enter flower measurements through an interactive HTML frontend. These values are sent to a Python Flask backend, where the trained KNN model processes the inputs and predicts the corresponding flower species.

The application supports **Multiclass Classification**, identifying three Iris species:

- Setosa
- Versicolor
- Virginica

The main objective of this project is to demonstrate the complete Machine Learning workflow, from dataset preprocessing and model training to deployment through a web application.

---

## 🎯 Project Objectives

- Understand the fundamentals of Machine Learning classification.
- Implement the K-Nearest Neighbors (KNN) algorithm.
- Perform multiclass classification using the Iris dataset.
- Understand dataset preprocessing and label encoding.
- Train and save a Machine Learning model using Pickle.
- Integrate a trained Machine Learning model with Flask.
- Develop an interactive frontend using HTML and CSS.
- Accept user inputs and generate real-time predictions.
- Understand the end-to-end Machine Learning deployment process.

---

## 📊 Dataset Description

The project uses the **Iris Flower Dataset**, a popular dataset used for learning and implementing classification algorithms.

The dataset contains measurements of Iris flowers belonging to three different species.

### Dataset Features

The model uses the following four independent features:

| Feature | Description | Unit |
|---|---|---|
| sepal_length | Length of the sepal | cm |
| sepal_width | Width of the sepal | cm |
| petal_length | Length of the petal | cm |
| petal_width | Width of the petal | cm |

### Target Variable

The target variable is `species`, which represents the flower category.

The dataset contains three classes:

| Species | Encoded Label |
|---|---:|
| Setosa | 0 |
| Versicolor | 1 |
| Virginica | 2 |

### Label Encoding

The categorical target variable is converted into numerical labels using Pandas mapping.

```python
df['species'] = df['species'].map({
    'setosa': 0,
    'versicolor': 1,
    'virginica': 2
})
```

This allows the classification algorithm to work with numerical target labels.

---

## 🧠 Machine Learning Algorithm

### K-Nearest Neighbors (KNN)

K-Nearest Neighbors is a supervised Machine Learning algorithm used for classification and regression problems.

In this project, KNN is used to classify an Iris flower into one of three species based on its four measurements.

### How KNN Works

1. The user provides four flower measurements.
2. The model receives the input features.
3. KNN calculates the distance between the input sample and the training samples.
4. It identifies the nearest K neighbors.
5. The majority class among the nearest neighbors determines the predicted species.
6. The predicted class is converted into the corresponding flower name.

### KNN Configuration

| Parameter | Value |
|---|---|
| Algorithm | K-Nearest Neighbors |
| Model Type | Supervised Learning |
| Learning Task | Multiclass Classification |
| Number of Classes | 3 |
| Number of Input Features | 4 |
| Number of Neighbors | 5 |
| Python Library | Scikit-learn |

---

## ⚙️ Project Workflow

The project follows an end-to-end Machine Learning development workflow.

```text
              Iris Dataset
                   |
                   v
          Data Preprocessing
                   |
                   v
             Label Encoding
                   |
                   v
          Feature Selection
                   |
                   v
          Train KNN Model
                   |
                   v
          Model Evaluation
                   |
                   v
          Save Model (.pkl)
                   |
                   v
          Flask Application
                   |
                   v
          HTML/CSS Frontend
                   |
                   v
          User Enters 4 Inputs
                   |
                   v
          Flask Backend
                   |
                   v
          Trained KNN Model
                   |
                   v
          Multiclass Prediction
                   |
                   v
       Setosa / Versicolor / Virginica
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend programming and model development |
| NumPy | Numerical operations and input array creation |
| Pandas | Dataset loading and preprocessing |
| Scikit-learn | Machine Learning model implementation |
| KNN | Multiclass classification algorithm |
| Pickle | Saving and loading the trained model |
| Flask | Backend web framework |
| HTML5 | Frontend structure |
| CSS3 | Frontend styling and responsive design |
| JavaScript | Frontend interaction |
| Jinja2 | Dynamic prediction result rendering |
| Git & GitHub | Version control and project hosting |

---

## 📁 Project Structure

```text
Iris-Flower-Classification/
│
├── app.py
│
├── KNN_Iris.pkl
│
├── README.md
│
├── requirements.txt
│
└── templates/
    │
    └── index.html
```

### File Description

| File | Description |
|---|---|
| `app.py` | Flask application containing backend prediction logic |
| `KNN_Iris.pkl` | Serialized trained KNN classification model |
| `index.html` | HTML and CSS frontend interface |
| `requirements.txt` | Python dependencies |
| `README.md` | Project documentation |

---

## 🔄 Implementation Details

### 1. Data Preprocessing

The dataset is loaded using Pandas.

The target column `species` is converted into numerical labels using mapping.

The four independent variables are selected as input features.

```python
X = df[[
    'sepal_length',
    'sepal_width',
    'petal_length',
    'petal_width'
]]

y = df['species'].map({
    'setosa': 0,
    'versicolor': 1,
    'virginica': 2
})
```

### 2. Model Training

The KNN classification algorithm is implemented using Scikit-learn.

```python
from sklearn.neighbors import KNeighborsClassifier
import pickle

model = KNeighborsClassifier(n_neighbors=5)

model.fit(X, y)

with open("KNN_Iris.pkl", "wb") as f:
    pickle.dump(model, f)
```

The trained model is saved as `KNN_Iris.pkl` for future use in the Flask application.

**Note:** If preprocessing such as StandardScaler is used during training, it must also be applied during prediction. Saving the complete preprocessing and model pipeline is recommended.

### 3. Backend Development Using Flask

The Flask application acts as the connection between the frontend and the trained Machine Learning model.

The backend performs the following operations:

- Loads the saved KNN model.
- Receives four input values from the HTML form.
- Converts input values into floating-point numbers.
- Arranges the values in the correct feature order.
- Sends the input array to the model.
- Receives the predicted class.
- Maps the numerical prediction to the corresponding flower species.
- Sends the prediction result back to the frontend.

### 4. Frontend Development Using HTML and CSS

The frontend provides an interactive interface where users can enter the four Iris flower measurements.

The input fields are:

1. Sepal Length (cm)
2. Sepal Width (cm)
3. Petal Length (cm)
4. Petal Width (cm)

After entering the values, users click the **Predict Iris Flower** button.

The form sends the input values to the Flask backend through an HTTP POST request.

### 5. Multiclass Prediction

The model returns one of three numerical class labels.

The backend converts the predicted label into the corresponding flower name.

```python
flower_mapping = {
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
}

result = flower_mapping.get(
    int(prediction_result),
    "Unexpected prediction result"
)
```

The final result is dynamically displayed on the HTML page using Jinja2 template rendering.

---

## 🖥️ Application Features

- User-friendly web interface.
- Four numerical input fields.
- Real-time model prediction after form submission.
- Three-class Iris flower classification.
- Integration of Python Machine Learning with Flask.
- Dynamic prediction result display.
- Input validation.
- Responsive frontend design.
- Reusable trained Machine Learning model.

---

## 🧪 Sample Testing

The following sample measurements can be used to test the application.

| Feature | Setosa | Versicolor | Virginica |
|---|---:|---:|---:|
| Sepal Length | 5.1 | 6.0 | 6.3 |
| Sepal Width | 3.5 | 2.7 | 3.3 |
| Petal Length | 1.4 | 5.1 | 6.0 |
| Petal Width | 0.2 | 1.6 | 2.5 |
| Expected Class | Setosa | Versicolor | Virginica |

*Note: These are representative test samples. Actual predictions depend on the trained model and its preprocessing configuration.*

---

## 🚀 Installation and Execution

Follow these steps to run the project on your local machine.

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Iris-Flower-Classification.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Iris-Flower-Classification
```

### Step 3: Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate the virtual environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Flask Application

```bash
python app.py
```

### Step 6: Open the Application

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

The Iris Flower Prediction System will be displayed.

Enter the four measurements and click the prediction button to view the classification result.

---

## 📦 Requirements

Create a `requirements.txt` file with the following dependencies:

```text
Flask
numpy
pandas
scikit-learn
```

Install all dependencies using:

```bash
pip install -r requirements.txt
```

For reproducible deployment, pin the package versions used when training and saving the model.

---

## 📈 Model Evaluation

The performance of the KNN classification model can be evaluated using the following classification metrics:

- Accuracy Score
- Confusion Matrix
- Precision
- Recall
- F1-Score
- Classification Report

Example evaluation code:

```python
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))
```

The actual model accuracy and evaluation results should be measured using a held-out test dataset and added here after running the evaluation.

---

## 🔮 Future Enhancements

The project can be extended with the following improvements:

- Add model accuracy visualization.
- Display prediction confidence or class probabilities.
- Add confusion matrix visualization.
- Compare KNN with Decision Tree, Random Forest, and Logistic Regression.
- Implement model optimization using GridSearchCV.
- Add input validation with appropriate measurement ranges.
- Deploy the application using a cloud hosting platform.
- Improve the frontend with interactive visualizations.

---

## 🎓 Learning Outcomes

Through this project, the following concepts were implemented and understood:

- Supervised Machine Learning.
- Multiclass Classification.
- K-Nearest Neighbors Algorithm.
- Feature Selection.
- Label Encoding.
- Model Training and Prediction.
- Model Serialization using Pickle.
- Flask Backend Development.
- HTML and CSS Frontend Development.
- Frontend and Backend Integration.
- Machine Learning Model Deployment.

---

## 👨‍💻 Author

**Yashodhar**

Data Scientist | Machine Learning Enthusiast | NLP Engineer

**Project:** Iris Flower Multiclass Classification Using KNN and Flask

**Organization:** Vihara Tech

---

## ⭐ Acknowledgements

- Scikit-learn documentation
- Flask documentation
- Pandas documentation
- NumPy documentation
- Iris Flower Dataset

---

## 📜 License

This project is intended for educational and learning purposes.

You may use, modify, and improve this project with appropriate attribution.

---

<p align="center">
  <b>Developed with ❤️ by Yashodhar | Vihara Tech</b>
</p>
