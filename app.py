from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
genai.configure(api_key=API_KEY)

app = Flask(__name__)

# Load trained model
model = load_model('waste_model_mobilenet.h5')
class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

def predict_image(img_path):
    """Preprocess and predict image"""
    img = Image.open(img_path).resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    pred = model.predict(img_array)
    class_idx = np.argmax(pred, axis=1)[0]
    confidence = np.max(pred) * 100
    waste_item = class_names[class_idx]
    return waste_item, confidence

def get_gemini_tip(waste_item):
    """Generate recycling tip using Gemini API"""
    prompt = (
        f"The user has {waste_item} waste. "
        f"Provide a short, clear recycling or reuse tip for this material. "
        f"Keep it under 3 sentences and easy to understand."
    )
    try:
        model_gemini = genai.GenerativeModel("gemini-2.5-flash")
        response = model_gemini.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"Error getting tip: {e}"

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    tip = None
    filename = None

    if request.method == "POST":
        if "image" not in request.files:
            return render_template("index.html", error="No file uploaded.")

        file = request.files["image"]

        if file.filename == "":
            return render_template("index.html", error="No file selected.")

        # Create uploads folder if not present
        upload_folder = "static/uploads"
        os.makedirs(upload_folder, exist_ok=True)

        # Save uploaded file
        filepath = os.path.join(upload_folder, file.filename)
        file.save(filepath)

        # Run prediction
        waste_item, confidence = predict_image(filepath)
        tip = get_gemini_tip(waste_item)

        result = waste_item
        filename = f"uploads/{file.filename}"  # this is for HTML display

    return render_template("index.html", result=result, confidence=confidence, tip=tip, filename=filename)


if __name__ == "__main__":
    app.run(debug=True)
