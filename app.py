from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

from healthbill.analyzer import analyze_document


BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
ALLOWED_EXTENSIONS = {"pdf", "png", "jpg", "jpeg", "tiff", "bmp"}

UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        if "bill_file" not in request.files:
            error = "No file uploaded."
        else:
            file = request.files["bill_file"]
            if not file or file.filename == "":
                error = "Please choose a file."
            elif not allowed_file(file.filename):
                error = "Unsupported file type."
            else:
                filename = secure_filename(file.filename)
                file_path = UPLOAD_DIR / filename
                file.save(file_path)
                try:
                    result = analyze_document(file_path)
                except Exception as exc:
                    error = f"Could not analyze document: {exc}"
                finally:
                    try:
                        os.remove(file_path)
                    except OSError:
                        pass

    return render_template("index.html", result=result, error=error)


if __name__ == "__main__":
    app.run(debug=True)
