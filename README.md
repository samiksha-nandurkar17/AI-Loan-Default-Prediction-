# AI-Based Loan Default Prediction

This project is a full-stack Flask application that predicts whether a customer is likely to default on a loan using machine learning. It includes user authentication, prediction history, dashboards, and an admin panel.

## Features
- Authentication: register, login, logout
- Loan prediction with three models: Logistic Regression, Decision Tree, Random Forest
- Model training and metrics export
- SQLite-backed persistence for users and predictions
- Responsive banking-themed UI

## Installation
1. Create and activate a virtual environment:
   - `python -m venv .venv`
   - `.venv\Scripts\activate`
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Train the model:
   - `python train_model.py`
4. Run the application:
   - `python app.py`

## Project Structure
- app.py: application entry point
- config.py: configuration settings
- extensions.py: Flask extensions
- models.py: SQLAlchemy models
- forms.py: form validation helpers
- routes.py: application routes
- train_model.py: model training pipeline
- predict.py: prediction logic
- templates/: HTML pages
- static/: CSS, JavaScript, and images

## Screenshots
Add screenshots here after running the app.

## Future Improvements
- Integrate a real loan dataset
- Add email notifications
- Introduce user roles beyond admin
- Add deployment to cloud platforms
