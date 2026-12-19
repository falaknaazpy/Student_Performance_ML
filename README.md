# Student Performance Prediction System

A Machine Learning-based web application developed using Flask and PostgreSQL to manage student records and predict student academic performance.

## Project Overview

The Student Performance Prediction System combines a Student Management System with a Machine Learning model.

It allows users to manage student information, enter academic performance details, generate predicted exam scores, and view performance records through an interactive dashboard.

## Technologies Used

- Python
- Flask
- Flask-SQLAlchemy
- PostgreSQL
- SQLAlchemy
- Pandas
- Scikit-learn
- Random Forest Regressor
- HTML
- CSS
- JavaScript
- Chart.js

## Machine Learning Model

- Algorithm: Random Forest Regressor
- Input Features:
  - Attendance
  - Hours Studied
  - Previous Scores
- Target Variable: Exam Score
- Model Evaluation:
  - MAE: 1.58
  - MSE: 6.93
  - RMSE: 2.63
  - R² Score: 0.51

## Key Features

- Student Registration and Management
- Add, View, Update and Delete Student Records
- PostgreSQL Database Integration
- Student Performance Prediction
- Automatic Prediction Storage
- View Performance Records
- Edit and Delete Performance Records
- Student Performance Dashboard
- Average, Highest and Lowest Predicted Score
- Student-wise Performance Visualization
- Input Validation and Error Handling

## Project Structure

The project maintains its existing folder structure.

Important project files include:

- app.py
- student_model.pkl
- requirements.txt
- .gitignore
- README.md
- templates/
- static/
- data/

## Installation and Setup

### 1. Clone the Repository

bash
git clone YOUR_GITHUB_REPOSITORY_URL


### 2. Navigate to Project Folder

bash
cd Student_Performance_ML


### 3. Create Virtual Environment

bash
python -m venv venv


### 4. Activate Virtual Environment

Windows:

bash
venv\Scripts\activate


### 5. Install Dependencies

bash
pip install -r requirements.txt


### 6. Configure Database

Create a PostgreSQL database and configure your database connection and password according to your local environment.

### 7. Run Application

bash
python app.py


Open your browser:

http://127.0.0.1:5000/

## Future Improvements

- Model performance improvement
- Additional student performance analytics
- Application deployment
- Improved dashboard and visualizations

## Author

Developed as a Python, Flask, PostgreSQL and Machine Learning project.