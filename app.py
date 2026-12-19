import os
import joblib
import pandas as pd

from pathlib import Path

from flask import Flask, render_template, request, redirect, url_for, jsonify
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import URL
from sqlalchemy.exc import IntegrityError 


app = Flask(__name__)

# LOAD MACHINE LEARNING MODEL

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "student_model_compressed.pkl")

print("ML Model Loaded Successfully!")

# DATABASE CONNECTION

app.config["SQLALCHEMY_DATABASE_URI"] = URL.create(
    drivername="postgresql+psycopg2",
    username="postgres",
    password=os.environ["DB_PASSWORD"],
    host="localhost",
    port=5432,
    database="flask_students"
)

db = SQLAlchemy(app)


# DATABASE MODEL(First Table)

class Student(db.Model):

    __tablename__ = "students"

    id = db.Column(db.Integer, primary_key=True, autoincrement=False)

    name = db.Column(db.String(100), nullable=False)

    course = db.Column(db.String(100), nullable=False)

    age = db.Column(db.Integer, nullable=False)


# DATABASE MODEL(Second Table)

class StudentPerformance(db.Model):

    __tablename__ = "student_performance"

    student_id = db.Column(
        db.Integer,
        db.ForeignKey("students.id"),
        primary_key=True
    )

    attendance = db.Column(db.Float, nullable=False)

    study_hours = db.Column(db.Float, nullable=False)

    previous_marks = db.Column(db.Float, nullable=False)

    assignment_score = db.Column(db.Float, nullable=True)

    internal_marks = db.Column(db.Float, nullable=True)

    final_marks = db.Column(db.Float, nullable=False) 



# CREATE DATABASE TABLES

with app.app_context():
    db.create_all()


# READ - DISPLAY ALL STUDENTS

@app.route("/")
def home():
    print("DATABASE:", db.engine.url.database)
    print("HOST:", db.engine.url.host)

    students = db.session.execute(
        db.select(Student).order_by(Student.id)
    ).scalars().all()

    print("STUDENT COUNT:", len(students))
    print("STUDENT DATA:", [
        {
            "id": s.id,
            "name": s.name,
            "course": s.course,
            "age": s.age
        }
        for s in students
    ])

    return render_template("index.html", students=students)


# STUDENT PERFORMANCE PREDICTION

@app.route("/predict", methods=["POST"])
def predict_performance():

    student_id = request.form.get("student_id", type=int)
    attendance = request.form.get("attendance", type=float)
    study_hours = request.form.get("study_hours", type=float)
    previous_marks = request.form.get("previous_marks", type=float)

    # Validate input
    if (
        student_id is None
        or attendance is None
        or study_hours is None
        or previous_marks is None
        or not 0 <= attendance <= 100
        or study_hours < 0
        or not 0 <= previous_marks <= 100
    ):
        return "Please enter valid performance details.", 400

    # Check existing student
    student = db.session.get(Student, student_id)

    if student is None:
        return "Student not found.", 404

    # Prepare input for ML model
    input_data = pd.DataFrame({
        "Attendance": [attendance],
        "Hours_Studied": [study_hours],
        "Previous_Scores": [previous_marks]
    })

    # Predict exam score
    prediction = round(float(model.predict(input_data)[0]), 2)

    # Create performance record
    performance = StudentPerformance(
        student_id=student_id,
        attendance=attendance,
        study_hours=study_hours,
        previous_marks=previous_marks,
        final_marks=prediction
    )

    try:
        db.session.add(performance)
        db.session.commit()

    except IntegrityError:
        db.session.rollback()
        return "Performance record already exists for this student.", 409

    except Exception as e:
        db.session.rollback()
        print("DATABASE ERROR:", e)
        return "Performance could not be saved.", 500

    return render_template(
        "prediction_result.html",
        student=student,
        prediction=prediction
    )

# STUDENT PERFORMANCE (Form)
@app.route("/performance", methods=["GET"])
def performance_form():

    students = db.session.execute(
        db.select(Student).order_by(Student.id)
    ).scalars().all()

    return render_template(
        "performance.html",
        students=students
    )


# DISPLAY ALL PERFORMANCE RECORDS

@app.route("/performance/records")
def performance_records():

    records = db.session.execute(
        db.select(StudentPerformance, Student)
        .join(
            Student,
            StudentPerformance.student_id == Student.id
        )
        .order_by(StudentPerformance.student_id)
    ).all()

    return render_template(
        "performance_records.html",
        records=records
    )


# STUDENT PERFORMANCE DASHBOARD

@app.route("/performance/dashboard")
def performance_dashboard():

    records = db.session.execute(
        db.select(StudentPerformance, Student)
        .join(Student, StudentPerformance.student_id == Student.id)
        .order_by(Student.id)
    ).all()

    total_students = len(records)

    scores = [performance.final_marks for performance, student in records]

    if scores:
        average_score = round(sum(scores) / len(scores), 2)
        highest_score = max(scores)
        lowest_score = min(scores)
    else:
        average_score = 0
        highest_score = 0
        lowest_score = 0

    student_labels = [
        f"{student.name} (ID: {student.id})"
        for performance, student in records
    ]

    predicted_scores = [
        performance.final_marks
        for performance, student in records
    ]

    return render_template(
        "performance_dashboard.html",
        total_students=total_students,
        average_score=average_score,
        highest_score=highest_score,
        lowest_score=lowest_score,
        student_labels=student_labels,
        predicted_scores=predicted_scores
    )




# EDIT PERFORMANCE RECORD

@app.route("/performance/edit/<int:student_id>", methods=["GET", "POST"])
def edit_performance(student_id):

    performance = db.session.get(
        StudentPerformance, student_id
    )

    if performance is None:
        return "Performance record not found.", 404

    student = db.session.get(Student, student_id)

    if request.method == "POST":

        attendance = request.form.get("attendance", type=float)
        study_hours = request.form.get("study_hours", type=float)
        previous_marks = request.form.get("previous_marks", type=float)

        if (
            attendance is None
            or study_hours is None
            or previous_marks is None
            or not 0 <= attendance <= 100
            or study_hours < 0
            or not 0 <= previous_marks <= 100
        ):
            return "Please enter valid performance details.", 400

        # Update inputs
        performance.attendance = attendance
        performance.study_hours = study_hours
        performance.previous_marks = previous_marks

        # Generate new prediction
        input_data = pd.DataFrame({
            "Attendance": [attendance],
            "Hours_Studied": [study_hours],
            "Previous_Scores": [previous_marks]
        })

        prediction = model.predict(input_data)[0]

        performance.final_marks = round(float(prediction), 2)

        try:
            db.session.commit()
        except Exception as e:
            db.session.rollback()
            print("UPDATE ERROR:", e)
            return "Performance update failed.", 500

        return redirect(url_for("performance_records"))

    return render_template(
        "edit_performance.html",
        performance=performance,
        student=student
    )


# DELETE PERFORMANCE RECORD

@app.route("/performance/delete/<int:student_id>", methods=["POST"])
def delete_performance(student_id):

    performance = db.session.get(
        StudentPerformance, student_id
    )

    if performance is None:
        return "Performance record not found.", 404

    try:
        db.session.delete(performance)
        db.session.commit()

    except Exception as e:
        db.session.rollback()
        print("DELETE ERROR:", e)
        return "Performance deletion failed.", 500

    return redirect(url_for("performance_records"))

# Display All Students

@app.route("/api/students", methods=["GET"])
def get_students():

    students = db.session.execute(
        db.select(Student).order_by(Student.id)
    ).scalars().all()

    student_list = []

    for student in students:

        student_list.append({
            "id": student.id,
            "name": student.name,
            "course": student.course,
            "age": student.age
        })

    return jsonify(student_list), 200

# Get Student by ID

@app.route("/api/students/<int:id>", methods=["GET"])
def get_student(id):

    student = db.get_or_404(Student, id)

    return jsonify({
        "id": student.id,
        "name": student.name,
        "course": student.course,
        "age": student.age
    }), 200

# CREATE - ADD STUDENT

@app.route("/add", methods=["GET", "POST"])
def add_student():

    if request.method == "POST":

        print("FORM RECEIVED:", request.form)

        student_id = request.form.get("id", type=int)

        name = request.form.get("name")
        course = request.form.get("course")
        age = request.form.get("age", type=int)

        print("ID:", student_id)

        print("NAME:", name)
        print("COURSE:", course)
        print("AGE:", age)

        if student_id is None or student_id < 1 or not name or not course or age is None or age < 0:
            print("VALIDATION FAILED")
            return "Please enter valid student details.", 400

        student = Student(
            id=student_id,
            name=name,
            course=course,
            age=age
        )

        try:
            db.session.add(student)
            db.session.commit()

            print("STUDENT SAVED! ID:", student.id)

        except Exception as e:
            db.session.rollback()
            print("DATABASE ERROR:", type(e).__name__)
            return "Database save failed. Check terminal.", 500

        return redirect(url_for("home"))

    return render_template("add_student.html")

# POST: Add New Student

@app.route("/api/students", methods=["POST"])
def add_student_api():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON data"}), 400

    student_id = data.get("id")
    name = data.get("name")
    course = data.get("course")
    age = data.get("age")

    # Validation
    if type(student_id) is not int or student_id < 1:
        return jsonify({"error": "Valid ID is required"}), 400

    if not isinstance(name, str) or not name.strip():
        return jsonify({"error": "Name is required"}), 400

    if not isinstance(course, str) or not course.strip():
        return jsonify({"error": "Course is required"}), 400

    if type(age) is not int or age < 0:
        return jsonify({"error": "Valid age is required"}), 400

    # Duplicate ID check
    existing_student = db.session.get(Student, student_id)

    if existing_student is not None:
        return jsonify({
            "error": "Student ID already exists"
        }), 409

    # Create student
    student = Student(
        id=student_id,
        name=name.strip(),
        course=course.strip(),
        age=age
    )

    try:
        db.session.add(student)
        db.session.commit()

    except IntegrityError:
        db.session.rollback()
        return jsonify({
            "error": "Student ID already exists"
        }), 409

    except Exception:
        db.session.rollback()
        return jsonify({
            "error": "Internal server error"
        }), 500

    return jsonify({
        "message": "Student added successfully!"
    }), 201

# UPDATE - EDIT STUDENT


@app.route("/edit/<int:id>", methods=["GET", "POST"])
def edit_student(id):

    student = db.get_or_404(Student, id)

    if request.method == "POST":

        student_id = request.form.get("id", type=int)
        name = request.form.get("name")
        course = request.form.get("course")
        age = request.form.get("age", type=int)

        if student_id is None or student_id < 1 or not name or not course or age is None or age < 0:
            return "Please enter valid student details.", 400

        # Update student details
        student.id = student_id
        student.name = name
        student.course = course
        student.age = age

        try:
            db.session.commit()
        except Exception as e:
            db.session.rollback()
            print("UPDATE ERROR:", type(e).__name__)
            return "Student update failed. Check ID or terminal.", 500

        return redirect(url_for("home"))

    return render_template("edit_student.html", student=student)


# PUT Student

@app.route("/api/students/<int:id>", methods=["PUT"])
def update_student_api(id):

    student = db.get_or_404(Student, id)

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON data"}), 400

    name = data.get("name")
    course = data.get("course")
    age = data.get("age")

    if not isinstance(name, str) or not name.strip():
        return jsonify({"error": "Name is required"}), 400

    if not isinstance(course, str) or not course.strip():
        return jsonify({"error": "Course is required"}), 400

    if type(age) is not int or age < 0:
        return jsonify({"error": "Valid age is required"}), 400

    student.name = name.strip()
    student.course = course.strip()
    student.age = age

    try:
        db.session.commit()

    except Exception:
        db.session.rollback()
        return jsonify({"error": "Update failed"}), 500

    return jsonify({
        "message": "Student updated successfully!"
    }), 200
 
 
 
# DELETE - REMOVE STUDENT

@app.route("/delete/<int:id>", methods=["POST"])
def delete_student(id):

    student = db.get_or_404(Student, id)

    db.session.delete(student)
    db.session.commit()

    return redirect(url_for("home"))


# Delete API code

@app.route("/api/students/<int:id>", methods=["DELETE"])
def delete_student_api(id):

    student = db.get_or_404(Student, id)

    db.session.delete(student)
    db.session.commit()

    return jsonify({
        "message": "Student deleted successfully!"
    }), 200

# RUN APPLICATION

print("Hello Falak", flush=True)

if __name__ == "__main__":
    print("Starting Flask", flush=True)
    app.run(debug=True)
