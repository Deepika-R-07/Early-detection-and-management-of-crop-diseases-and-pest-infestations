
import os
from pymongo import MongoClient
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Get MongoDB connection URL
MONGO_URI = os.getenv("MONGO_URI")

# Connect to MongoDB
client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=10000)

# Select database
db = client["crop_disease_db"]

# Collections
users_collection = db["users"]
predictions_collection = db["predictions"]
environment_collection = db["environmental_data"]


def test_connection():
    try:
        client.admin.command("ping")
        print("MongoDB Connected Successfully!")
        print("Database Name:", db.name)

    except Exception as e:
        print("MongoDB Connection Failed!")
        print("Error:", e)


if __name__ == "__main__":
    test_connection()

