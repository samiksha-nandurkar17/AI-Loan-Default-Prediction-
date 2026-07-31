from flask import flash


def validate_registration_form(username, email, password, confirm_password):
    """Validate registration inputs and return a list of errors."""
    errors = []
    if not username or len(username.strip()) < 3:
        errors.append("Username must be at least 3 characters long.")
    if not email or "@" not in email:
        errors.append("Please provide a valid email address.")
    if not password or len(password) < 6:
        errors.append("Password must be at least 6 characters long.")
    if password != confirm_password:
        errors.append("Passwords do not match.")
    return errors


def validate_login_form(email, password):
    """Validate login inputs."""
    errors = []
    if not email or "@" not in email:
        errors.append("Please provide a valid email address.")
    if not password:
        errors.append("Password is required.")
    return errors


def validate_prediction_form(data):
    """Validate loan prediction form inputs."""
    errors = []
    required_fields = [
        "gender",
        "married",
        "dependents",
        "education",
        "self_employed",
        "applicant_income",
        "coapplicant_income",
        "loan_amount",
        "loan_amount_term",
        "credit_history",
        "property_area",
    ]
    for field in required_fields:
        if field not in data or not str(data[field]).strip():
            errors.append(f"{field.replace('_', ' ').title()} is required.")
    try:
        float(data.get("applicant_income", 0))
        float(data.get("coapplicant_income", 0))
        float(data.get("loan_amount", 0))
        float(data.get("loan_amount_term", 0))
        float(data.get("credit_history", 0))
    except (TypeError, ValueError):
        errors.append("Income and loan amount fields must be numeric.")
    return errors
