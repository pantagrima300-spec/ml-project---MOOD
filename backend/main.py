from fastapi import FastAPI
from pydantic import BaseModel
import pickle
from fastapi.middleware.cors import CORSMiddleware
import random
from datetime import datetime

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Request schema
class InputText(BaseModel):
    text: str

# 🧠 Mood history storage
mood_history = []

# 🎭 Meme dataset
memes = {
    "happy": [
        "https://i.imgflip.com/1bij.jpg",
        "https://i.imgflip.com/26am.jpg",
        "https://i.imgflip.com/4t0m5.jpg",
        "https://i.imgflip.com/2wifvo.jpg"
    ],
    "sad": [
        "https://i.imgflip.com/1g8my4.jpg",
        "https://i.imgflip.com/30b1gx.jpg",
        "https://i.imgflip.com/3si4.jpg"
    ],
    "angry": [
        "https://i.imgflip.com/9ehk.jpg",
        "https://i.imgflip.com/1otk96.jpg",
        "https://i.imgflip.com/3vzej.jpg"
    ],
    "excited": [
        "https://i.imgflip.com/30b1gx.jpg",
        "https://i.imgflip.com/1ihzfe.jpg",
        "https://i.imgflip.com/4acd7j.jpg"
    ],
    "bored": [
        "https://i.imgflip.com/2fm6x.jpg",
        "https://i.imgflip.com/1ur9b0.jpg"
    ],
    "scared": [
        "https://i.imgflip.com/2wifvo.jpg",
        "https://i.imgflip.com/4t0m5.jpg"
    ],
    "stressed": [
        "https://i.imgflip.com/26am.jpg",
        "https://i.imgflip.com/1otk96.jpg"
    ],
    "confused": [
        "https://i.imgflip.com/1ur9b0.jpg",
        "https://i.imgflip.com/3vzej.jpg"
    ],
    "loved": [
        "https://i.imgflip.com/1bij.jpg",
        "https://i.imgflip.com/4acd7j.jpg"
    ]
}
@app.get("/")
def home():
    return {"message": "API running 🔥"}

# 🔥 PREDICT + SAVE MOOD
@app.post("/predict")
def predict(data: InputText):
    vec = vectorizer.transform([data.text])
    mood = model.predict(vec)[0]

    # Save mood with date
    mood_history.append({
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "mood": mood
    })

    return {
        "mood": mood,
        "meme": random.choice(memes.get(mood, memes["happy"]))
    }

# 📊 GET HISTORY
@app.get("/history")
def get_history():
    return mood_history