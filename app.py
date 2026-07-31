import os
import json
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, session, url_for
from flask_login import current_user, login_required, login_user, logout_user

from config import Config, DevelopmentConfig
from database import init_database
from extensions import db, login_manager, migrate
from models import Prediction, User
from predict import predict_from_form
from train_model import load_dataset, preprocess_dataset, train_models
from forms import validate_login_form, validate_prediction_form, validate_registration_form

app = Flask(__name__)
app.config.from_object(DevelopmentConfig)

# Initialize extensions
db.init_app(app)
login_manager.init_app(app)
migrate.init_app(app, db)

# Register routes
from routes import main_bp

app.register_blueprint(main_bp)


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


@app.cli.command("init-db")
def init_db_command():
    """Initialize the database."""
    init_database(app)
    print("Database initialized.")


if __name__ == "__main__":
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    init_database(app)
    app.run(debug=True, host="0.0.0.0", port=5000)
