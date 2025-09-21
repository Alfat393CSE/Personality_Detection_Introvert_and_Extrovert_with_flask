import pickle
import pandas as pd
from flask import Flask, request, render_template
import warnings
import scipy.sparse as sp

warnings.filterwarnings("ignore")

# Load trained model and preprocessor
MODEL_PATH = "svm_rbf_model_all_features.pkl"
PREPROCESSOR_PATH = "preprocessor.pkl"

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(PREPROCESSOR_PATH, "rb") as f:
    preprocessor = pickle.load(f)

# Flask app
app = Flask(__name__)

# Define numeric and categorical columns (for type conversion)
numeric_cols = ["Time_spent_Alone", "Social_event_attendance", "Going_outside",
                "Friends_circle_size", "Post_frequency"]

categorical_cols = ["Stage_fear", "Drained_after_socializing"]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get form data
        input_data = request.form.to_dict()

        # Convert numeric fields to float
        for col in numeric_cols:
            input_data[col] = float(input_data[col])

        # Convert to DataFrame
        X_input = pd.DataFrame([input_data])

        # Transform using fitted preprocessor
        X_processed = preprocessor.transform(X_input)

        # Convert sparse to dense if needed
        if sp.issparse(X_processed):
            X_processed = X_processed.toarray()

        # Predict
        prediction = model.predict(X_processed)[0]
        confidence = model.predict_proba(X_processed).max() * 100

        # Render result.html
        return render_template("result.html", prediction=prediction, confidence=f"{confidence:.2f}%")

    except Exception as e:
        return f"Error: {e}"


if __name__ == "__main__":
    app.run(debug=True)
