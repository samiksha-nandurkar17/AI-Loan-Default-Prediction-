import json
import os
from pathlib import Path

from flask import Blueprint, flash, jsonify, redirect, render_template, request, send_file, url_for
from flask_login import current_user, login_required, login_user, logout_user

from database import init_database
from extensions import db
from forms import validate_login_form, validate_prediction_form, validate_registration_form
from models import Prediction, User
from predict import predict_from_form
from train_model import load_dataset, preprocess_dataset, train_models

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def home():
    return render_template("home.html")


@main_bp.route("/about")
def about():
    return render_template("about.html")


@main_bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        errors = validate_registration_form(username, email, password, confirm_password)
        if User.query.filter_by(email=email).first():
            errors.append("Email already registered.")
        if User.query.filter_by(username=username).first():
            errors.append("Username already exists.")
        if errors:
            for error in errors:
                flash(error, "danger")
            return render_template("register.html")

        user = User(username=username, email=email)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        login_user(user)
        flash("Registration successful. Welcome!", "success")
        return redirect(url_for("main.dashboard"))
    return render_template("register.html")


@main_bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        errors = validate_login_form(email, password)
        user = User.query.filter_by(email=email).first()
        if errors or not user or not user.check_password(password):
            if not errors:
                flash("Invalid email or password.", "danger")
            for error in errors:
                flash(error, "danger")
            return render_template("login.html")
        login_user(user)
        flash("Login successful.", "success")
        return redirect(url_for("main.dashboard"))
    return render_template("login.html")


@main_bp.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("main.home"))


@main_bp.route("/dashboard")
@login_required
def dashboard():
    total_customers = User.query.count()
    total_predictions = Prediction.query.count()
    approved = Prediction.query.filter_by(predicted_label="Y").count()
    rejected = Prediction.query.filter_by(predicted_label="N").count()
    metrics_path = Path(__file__).resolve().parent / "artifacts" / "metrics.json"
    accuracy = 0.0
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as handle:
            accuracy = json.load(handle).get("accuracy", 0.0)
    return render_template(
        "dashboard.html",
        total_customers=total_customers,
        total_predictions=total_predictions,
        approved=approved,
        rejected=rejected,
        accuracy=accuracy,
    )


@main_bp.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    if request.method == "POST":
        errors = validate_prediction_form(request.form)
        if errors:
            for error in errors:
                flash(error, "danger")
            return render_template("predict.html")

        result = predict_from_form(request.form)
        entry = Prediction(
            user_id=current_user.id,
            input_data=json.dumps(dict(request.form)),
            predicted_label=result["prediction"],
            confidence=result["confidence"],
            probability=result["probability"],
            risk_level=result["risk_level"],
            reason=result["reason"],
        )
        db.session.add(entry)
        db.session.commit()

        return render_template(
            "prediction_result.html",
            result=result,
            prediction=entry,
            approved=result["prediction"] == "Y",
        )
    return render_template("predict.html")


@main_bp.route("/history")
@login_required
def history():
    predictions = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.created_at.desc()).all()
    return render_template("history.html", predictions=predictions)


@main_bp.route("/admin")
@login_required
def admin_dashboard():
    if not current_user.is_admin:
        flash("You are not authorized to access the admin panel.", "danger")
        return redirect(url_for("main.dashboard"))
    users = User.query.order_by(User.created_at.desc()).all()
    predictions = Prediction.query.order_by(Prediction.created_at.desc()).all()
    return render_template("admin.html", users=users, predictions=predictions)


@main_bp.route("/admin/delete_user/<int:user_id>", methods=["POST"])
@login_required
def delete_user(user_id):
    if not current_user.is_admin:
        flash("You are not authorized to perform this action.", "danger")
        return redirect(url_for("main.dashboard"))
    user = User.query.get_or_404(user_id)
    db.session.delete(user)
    db.session.commit()
    flash("User deleted successfully.", "success")
    return redirect(url_for("main.admin_dashboard"))


@main_bp.route("/admin/retrain", methods=["POST"])
@login_required
def retrain_model():
    if not current_user.is_admin:
        flash("You are not authorized to perform this action.", "danger")
        return redirect(url_for("main.dashboard"))
    dataset_path = Path(__file__).resolve().parent / "loan_prediction.csv"
    if not dataset_path.exists():
        flash("Dataset file is missing.", "danger")
        return redirect(url_for("main.admin_dashboard"))
    df = load_dataset(dataset_path)
    features, target = preprocess_dataset(df)
    train_models(features, target)
    flash("Model retrained successfully.", "success")
    return redirect(url_for("main.admin_dashboard"))


@main_bp.route("/admin/upload", methods=["POST"])
@login_required
def upload_dataset():
    if not current_user.is_admin:
        flash("You are not authorized to perform this action.", "danger")
        return redirect(url_for("main.dashboard"))
    file = request.files.get("dataset")
    if file and file.filename.endswith(".csv"):
        destination = Path(__file__).resolve().parent / "loan_prediction.csv"
        file.save(destination)
        flash("Dataset uploaded successfully.", "success")
    else:
        flash("Please upload a valid CSV file.", "danger")
    return redirect(url_for("main.admin_dashboard"))


@main_bp.route("/admin/download_model")
@login_required
def download_model():
    if not current_user.is_admin:
        flash("You are not authorized to perform this action.", "danger")
        return redirect(url_for("main.dashboard"))
    model_path = Path(__file__).resolve().parent / "artifacts" / "best_model.joblib"
    if not model_path.exists():
        flash("Model file does not exist yet.", "danger")
        return redirect(url_for("main.admin_dashboard"))
    return send_file(model_path, as_attachment=True, download_name="best_model.joblib")


@main_bp.route("/plots/<path:filename>")
def serve_plot(filename):
    plot_path = Path(__file__).resolve().parent / "artifacts" / "plots" / filename
    if plot_path.exists():
        return send_file(plot_path, mimetype="image/png")
    return redirect(url_for("main.dashboard"))


@main_bp.errorhandler(404)
def page_not_found(error):
    return render_template("404.html"), 404
