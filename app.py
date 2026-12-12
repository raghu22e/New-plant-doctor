import logging
import os
import uuid
from functools import wraps

from flask import (Flask, flash, jsonify, redirect, render_template, request,
                   send_from_directory, session, url_for)
from pymongo import MongoClient
from werkzeug.security import check_password_hash, generate_password_hash

from services import geo, predictor
from services.forecast import upcoming_risks
from services.rag import KB_BY_ID, treatment_plan

logging.basicConfig(level=logging.INFO)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "change-this-secret-key")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB uploads

client = MongoClient(os.environ.get("MONGO_URI", "mongodb://127.0.0.1:27017/"))
db = client["plant_disease_db"]
users_collection = db["users"]

UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def login_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if "username" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return wrapper


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def parse_coords(lat, lon):
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        return None
    if -90 <= lat <= 90 and -180 <= lon <= 180:
        return lat, lon
    return None


def pretty_label(class_id):
    entry = KB_BY_ID.get(class_id)
    return f"{entry['crop']}: {entry['name']}" if entry else class_id.replace("___", ": ").replace("_", " ")


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]
        email = request.form["email"].strip()
        if users_collection.find_one({"username": username}):
            flash("That username is taken. Pick another one.")
            return redirect(url_for("register"))
        users_collection.insert_one({
            "username": username,
            "password": generate_password_hash(password),
            "email": email,
        })
        flash("Account created. Sign in to start a diagnosis.")
        return redirect(url_for("login"))
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = users_collection.find_one({"username": request.form["username"].strip()})
        if user and check_password_hash(user["password"], request.form["password"]):
            session["username"] = user["username"]
            return redirect(url_for("diagnose"))
        flash("Username or password is incorrect.")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.pop("username", None)
    return redirect(url_for("home"))


@app.route("/api/location")
@login_required
def api_location():
    """Called by the browser after the user shares their location."""
    coords = parse_coords(request.args.get("lat"), request.args.get("lon"))
    if not coords:
        return jsonify({"error": "Invalid coordinates"}), 400
    lat, lon = coords
    place = geo.reverse_geocode(lat, lon)
    wx = geo.weather(lat, lon)
    return jsonify({**place, "lat": lat, "lon": lon, "current": wx["current"] if wx else None})


@app.route("/uploads/<path:name>")
@login_required
def uploaded_file(name):
    return send_from_directory(UPLOAD_FOLDER, name)


@app.route("/upload", methods=["GET", "POST"])
@app.route("/diagnose", methods=["GET", "POST"])
@login_required
def diagnose():
    if request.method == "GET":
        return render_template("upload.html", model_error=predictor.model_status())

    file = request.files.get("file")
    if not file or file.filename == "":
        flash("Choose a leaf photo first.")
        return redirect(url_for("diagnose"))
    if not allowed_file(file.filename):
        flash("That file type isn't supported. Use a JPG, PNG or WEBP photo.")
        return redirect(url_for("diagnose"))

    ext = file.filename.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)

    try:
        ranked = predictor.predict(path)
    except Exception as exc:
        flash(f"Couldn't analyse the photo: {exc}")
        return redirect(url_for("diagnose"))

    disease_id, confidence = ranked[0]
    entry = KB_BY_ID[disease_id]

    # Location is optional: everything below degrades gracefully without it.
    location, wx, risks, news = None, None, [], []
    coords = parse_coords(request.form.get("lat"), request.form.get("lon"))
    if coords:
        lat, lon = coords
        location = {**geo.reverse_geocode(lat, lon), "lat": lat, "lon": lon}
        wx = geo.weather(lat, lon)
        risks = upcoming_risks(wx, lat, focus_crop=entry["crop"])
        crops = [entry["crop"]] + [r["crop"] for r in risks if r["level"] != "low"]
        news = geo.regional_news(crops, location["region"], location["country"])

    plan = treatment_plan(disease_id, wx["current"] if wx else None)

    return render_template(
        "result.html",
        image_url=url_for("uploaded_file", name=filename),
        entry=entry,
        confidence=confidence,
        alternatives=[(pretty_label(c), p) for c, p in ranked[1:4]],
        plan=plan,
        location=location,
        weather=wx,
        risks=risks,
        news=news,
    )


@app.errorhandler(413)
def too_large(_):
    flash("That photo is over 10 MB. Use a smaller image.")
    return redirect(url_for("diagnose"))


if __name__ == "__main__":
    import threading
    # Load the model in the background so the first diagnosis isn't slow.
    threading.Thread(target=predictor.get_model, daemon=True).start()
    app.run(debug=os.environ.get("FLASK_DEBUG", "1") == "1", port=int(os.environ.get("PORT", 5000)))
