
from flask import (
    Flask,
    request,
    jsonify,
    render_template,
    session,
    redirect,
    url_for
)

from functools import wraps

import tensorflow as tf
import numpy as np
import json
import os
import uuid

from PIL import Image
from dotenv import load_dotenv

from gradcam_utils import generate_gradcam
from risk_assessment import calculate_risk
from recommendations import get_recommendations

from mongo_database import (
    create_table,
    save_prediction,
    get_history,
    register_user,
    authenticate_user
)


# =====================================
# INITIALIZATION
# =====================================

load_dotenv()

app = Flask(__name__)

app.secret_key = os.getenv("FLASK_SECRET_KEY")

if not app.secret_key:
    raise ValueError(
        "FLASK_SECRET_KEY is missing in .env file"
    )

# Session security
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

# Initialize MongoDB
create_table()

# Create folders
os.makedirs("static/results", exist_ok=True)
os.makedirs("uploads", exist_ok=True)


# =====================================
# LOAD AI MODELS
# =====================================

# Disease model
disease_model = tf.keras.models.load_model(
    "model/crop_disease_model.keras"
)

with open("model/class_names.json", "r") as file:
    disease_classes = json.load(file)


# Pest model
pest_model = tf.keras.models.load_model(
    "model/pest_detection_model.keras"
)

with open("model/pest_class_names.json", "r") as file:
    pest_classes = json.load(file)


# =====================================
# LOGIN PROTECTION
# =====================================

def login_required(f):

    @wraps(f)
    def decorated_function(*args, **kwargs):

        if "user_id" not in session:
            return redirect(url_for("login"))

        return f(*args, **kwargs)

    return decorated_function


def api_login_required(f):

    @wraps(f)
    def decorated_function(*args, **kwargs):

        if "user_id" not in session:
            return jsonify({
                "error": "Please login to continue"
            }), 401

        return f(*args, **kwargs)

    return decorated_function


# =====================================
# HOME PAGE
# =====================================

@app.route("/")
@login_required
def home():

    return render_template(
        "index.html",
        user_name=session.get("user_name")
    )


# =====================================
# USER REGISTRATION
# =====================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form.get(
            "name", ""
        ).strip()

        email = request.form.get(
            "email", ""
        ).strip()

        password = request.form.get(
            "password", ""
        )

        if not name or not email or not password:

            return render_template(
                "register.html",
                error="Please fill all fields"
            )

        if len(password) < 8:

            return render_template(
                "register.html",
                error="Password must contain at least 8 characters"
            )

        try:

            success, message = register_user(
                name,
                email,
                password
            )

            if success:

                return redirect(
                    url_for("login")
                )

            return render_template(
                "register.html",
                error=message
            )

        except Exception:

            return render_template(
                "register.html",
                error="Registration failed. Please try again."
            )

    return render_template("register.html")


# =====================================
# USER LOGIN
# =====================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        )

        password = request.form.get(
            "password", ""
        )

        try:

            user = authenticate_user(
                email,
                password
            )

            if user:

                session.clear()

                session["user_id"] = str(
                    user["_id"]
                )

                session["user_name"] = user["name"]

                return redirect(
                    url_for("home")
                )

            return render_template(
                "login.html",
                error="Invalid email or password"
            )

        except Exception:

            return render_template(
                "login.html",
                error="Login failed. Please try again."
            )

    return render_template("login.html")


# =====================================
# USER LOGOUT
# =====================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(
        url_for("login")
    )


# =====================================
# PREDICTION HISTORY PAGE
# =====================================

@app.route("/history-page")
@login_required
def history_page():

    return render_template(
        "history.html"
    )


# =====================================
# ANALYTICS PAGE
# =====================================

@app.route("/analytics")
@login_required
def analytics():

    return render_template(
        "analytics.html"
    )


# =====================================
# DISEASE AND PEST DETECTION
# =====================================

@app.route("/predict", methods=["POST"])
@api_login_required
def predict():

    if "image" not in request.files:

        return jsonify({
            "error": "Please upload an image"
        }), 400

    if "model_type" not in request.form:

        return jsonify({
            "error": "Please select detection type"
        }), 400

    file = request.files["image"]

    model_type = request.form["model_type"]

    if file.filename == "":

        return jsonify({
            "error": "No image selected"
        }), 400

    if model_type not in ["disease", "pest"]:

        return jsonify({
            "error": "Invalid detection type"
        }), 400

    try:

        # Image preprocessing
        image = Image.open(file).convert("RGB")

        image = image.resize((224, 224))

        image_array = np.array(image) / 255.0

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # Select AI model
        if model_type == "disease":

            model = disease_model

            class_names = disease_classes

        else:

            model = pest_model

            class_names = pest_classes

        # AI prediction
        predictions = model.predict(
            image_array,
            verbose=0
        )

        predicted_index = int(
            np.argmax(predictions[0])
        )

        confidence = (
            float(predictions[0][predicted_index]) * 100
        )

        prediction = class_names[predicted_index]

        # Management recommendations
        management_recommendations = (
            get_recommendations(prediction)
        )

        # Generate Grad-CAM
        filename = (
            f"gradcam_{uuid.uuid4().hex}.png"
        )

        output_path = os.path.join(
            "static",
            "results",
            filename
        )

        generate_gradcam(
            model,
            image_array,
            output_path
        )

        # Save prediction in MongoDB
        save_prediction(
            file.filename,
            model_type,
            prediction,
            round(confidence, 2)
        )

        return jsonify({

            "detection_type": model_type,

            "prediction": prediction,

            "confidence": round(confidence, 2),

            "gradcam_image": (
                "/" + output_path.replace("\\", "/")
            ),

            "recommendations": management_recommendations,

            "message": "Prediction completed successfully"

        })

    except Exception as e:

        print("Prediction Error:", e)

        return jsonify({
            "error": "Prediction failed. Please try another image."
        }), 500


# =====================================
# ENVIRONMENTAL RISK ASSESSMENT
# =====================================

@app.route("/assess-risk", methods=["POST"])
@api_login_required
def assess_risk():

    try:

        data = request.get_json(
            silent=True
        ) or {}

        temperature = float(
            data["temperature"]
        )

        humidity = float(
            data["humidity"]
        )

        rainfall = float(
            data["rainfall"]
        )

        if not -10 <= temperature <= 60:

            return jsonify({
                "error": "Temperature must be between -10 and 60 °C"
            }), 400

        if not 0 <= humidity <= 100:

            return jsonify({
                "error": "Humidity must be between 0 and 100%"
            }), 400

        if rainfall < 0:

            return jsonify({
                "error": "Rainfall cannot be negative"
            }), 400

        result = calculate_risk(
            temperature,
            humidity,
            rainfall
        )

        return jsonify({

            "temperature": temperature,

            "humidity": humidity,

            "rainfall": rainfall,

            "risk_score": result["risk_score"],

            "risk_level": result["risk_level"],

            "reasons": result["reasons"],

            "message": "Environmental risk assessment completed successfully"

        })

    except (KeyError, TypeError, ValueError):

        return jsonify({
            "error": "Please enter valid environmental values"
        }), 400

    except Exception as e:

        print("Risk Assessment Error:", e)

        return jsonify({
            "error": "Risk assessment failed"
        }), 500


# =====================================
# PREDICTION HISTORY API
# =====================================

@app.route("/history", methods=["GET"])
@api_login_required
def history():

    try:

        records = get_history()

        history_data = []

        for record in records:

            history_data.append({

                "id": record[0],

                "image_name": record[1],

                "detection_type": record[2],

                "prediction": record[3],

                "confidence": record[4],

                "created_at": record[5]

            })

        return jsonify(history_data)

    except Exception as e:

        print("History Error:", e)

        return jsonify({
            "error": "Unable to retrieve prediction history"
        }), 500


# =====================================
# RUN APPLICATION
# =====================================

if __name__ == "__main__":

    app.run(
        debug=True
    )
