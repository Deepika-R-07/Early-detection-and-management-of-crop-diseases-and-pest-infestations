from werkzeug.security import generate_password_hash, check_password_hash
import os
from datetime import datetime

from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")

if not MONGO_URI:
    raise ValueError("MONGO_URI is missing in .env file")

client = MongoClient(
    MONGO_URI,
    serverSelectionTimeoutMS=10000
)

db = client["crop_disease_db"]

predictions_collection = db["predictions"]
users_collection = db["users"]
environment_collection = db["environmental_data"]


def create_table():
    # Keep the existing app.py function name for compatibility.
    client.admin.command("ping")
    predictions_collection.create_index(
        [("created_at", -1)]
    )
    print("MongoDB collections are ready!")


def save_prediction(image_name, detection_type, prediction, confidence):
    record = {
        "image_name": image_name,
        "detection_type": detection_type,
        "prediction": prediction,
        "confidence": confidence,
        "created_at": datetime.now()
    }

    predictions_collection.insert_one(record)


def get_history():
    records = predictions_collection.find().sort(
        "created_at", -1
    )

    history = []

    for record in records:
        created_at = record.get("created_at")

        if created_at:
            created_at = created_at.strftime("%Y-%m-%d %H:%M:%S")

        history.append((
            str(record["_id"]),
            record.get("image_name", ""),
            record.get("detection_type", ""),
            record.get("prediction", ""),
            record.get("confidence", 0),
            created_at
        ))

    return history
def register_user(name, email, password):

    email = email.strip().lower()

    # Check whether email already exists
    existing_user = users_collection.find_one({
        "email": email
    })

    if existing_user:
        return False, "Email already registered"

    # Hash password securely
    hashed_password = generate_password_hash(password)

    user = {
        "name": name.strip(),
        "email": email,
        "password": hashed_password,
        "created_at": datetime.now()
    }

    users_collection.insert_one(user)

    return True, "Registration successful"


def authenticate_user(email, password):

    email = email.strip().lower()

    user = users_collection.find_one({
        "email": email
    })

    if user and check_password_hash(
        user["password"], password
    ):
        return user

    return None