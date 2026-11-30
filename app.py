
import pickle
import numpy as np

from flask import Flask, render_template, request

app = Flask(__name__)

# Load the trained Iris multiclass classification model
with open("KNN_Multilable_Model.pkl", "rb") as f:
    model = pickle.load(f)


# Home page
@app.route("/")
def fun():
    return render_template("index.html")


# Prediction route
@app.route("/predict", methods=["POST"])
def prediction():

    try:
        # Extract four Iris input features
        sepal_length = float(request.form["sepal_length"])
        sepal_width = float(request.form["sepal_width"])
        petal_length = float(request.form["petal_length"])
        petal_width = float(request.form["petal_width"])

        # Arrange features in the exact training order
        features = np.array([[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]])

        # Predict using the trained KNN model
        prediction_result = model.predict(features)[0]

        # Convert predicted class into flower name
        flower_mapping = {
            0: "Setosa",
            1: "Versicolor",
            2: "Virginica"
        }

        result = flower_mapping.get(
            int(prediction_result),
            "Unexpected prediction result"
        )

        return render_template(
            "index.html",
            prediction_text="Predicted Iris Flower: " + result
        )

    except (ValueError, KeyError):
        return render_template(
            "index.html",
            prediction_text="Please enter valid values in all fields."
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text="Prediction error: " + str(e)
        )


if __name__ == "__main__":
    app.run(debug=True)
