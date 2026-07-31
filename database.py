import os
from pathlib import Path

from extensions import db
from models import User


def init_database(app):
    """Initialize the database and create the default admin account."""
    app.config.setdefault("UPLOAD_FOLDER", str(Path(__file__).resolve().parent / "uploads"))
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    with app.app_context():
        db.create_all()
        create_default_admin()


def create_default_admin():
    """Create a default admin account on first run."""
    admin = User.query.filter_by(email="admin@loan.com").first()
    if admin is None:
        admin = User(username="admin", email="admin@loan.com", is_admin=True)
        admin.set_password("admin123")
        db.session.add(admin)
        db.session.commit()
