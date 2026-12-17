import logging
import os
import uuid
from pathlib import Path

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

from predict import predict_plant_disease

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


@app.errorhandler(413)
def file_too_large(_):
    return render_template(
        "index.html", error="Image is too large. Maximum size is 10 MB."
    ), 413


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return render_template("index.html", error="Please select an image.")

    file = request.files["file"]

    if file.filename == "":
        return render_template("index.html", error="No image selected.")

    if not allowed_file(file.filename):
        return render_template(
            "index.html", error="Only JPG and PNG images are allowed."
        )

    safe_name = secure_filename(file.filename)

    if not safe_name:
        return render_template("index.html", error="Invalid file name.")

    # Unique prefix so uploads never overwrite each other
    filename = f"{uuid.uuid4().hex}_{safe_name}"
    image_path = Path(app.config["UPLOAD_FOLDER"]) / filename

    file.save(image_path)

    try:
        result = predict_plant_disease(str(image_path))

        # Non-leaf images
        if result["status"] == "error":
            return render_template(
                "index.html",
                error=result["message"],
                image_file=filename,
            )

        return render_template(
            "index.html",
            prediction=result,
            image_file=filename,
        )

    except Exception:
        logger.exception("Prediction failed for %s", filename)
        return render_template(
            "index.html",
            error="Something went wrong while analyzing the image. "
                  "Please try again with a different image.",
        )


if __name__ == "__main__":
    # Debug only when you ask for it:  set FLASK_DEBUG=1  (Windows)
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")