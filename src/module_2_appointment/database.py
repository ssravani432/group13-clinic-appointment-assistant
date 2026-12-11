"""Database access and persistence for the clinic appointment assistant."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "clinic.db"

DOCTORS = [
    ("Dr. Ananya Sharma", "Dermatology"),
    ("Dr. Rahul Verma", "Cardiology"),
    ("Dr. Priya Reddy", "General Medicine"),
    ("Dr. Kiran Kumar", "Pediatrics"),
    ("Dr. Meera Rao", "Orthopedics"),
]

TIME_SLOTS = ["10:00 AM", "11:00 AM", "02:00 PM", "03:30 PM"]


@contextmanager
def get_connection():
    """Yield a transactional SQLite connection and always close it."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize_database():
    """Create the clinic tables and seed doctors when the database is empty."""
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS doctors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                specialization TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS appointments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_name TEXT NOT NULL,
                doctor_id INTEGER NOT NULL,
                appointment_date TEXT NOT NULL,
                appointment_time TEXT NOT NULL,
                status TEXT DEFAULT 'Booked',
                FOREIGN KEY (doctor_id) REFERENCES doctors(id),
                UNIQUE (doctor_id, appointment_date,
                        appointment_time)
            )
        """)

        count = conn.execute(
            "SELECT COUNT(*) FROM doctors"
        ).fetchone()[0]

        if count == 0:
            conn.executemany(
                "INSERT INTO doctors (name, specialization) VALUES (?, ?)",
                DOCTORS
            )


def get_doctors(specialization=None):
    """Return doctors, optionally filtered by specialization."""
    with get_connection() as conn:
        if specialization:
            return conn.execute(
                """SELECT id, name, specialization
                   FROM doctors
                   WHERE LOWER(specialization) = LOWER(?)""",
                (specialization,)
            ).fetchall()

        return conn.execute(
            "SELECT id, name, specialization FROM doctors"
        ).fetchall()


def get_available_slots(doctor_id, appointment_date):
    """Return unbooked time slots for a doctor on a specific date."""
    with get_connection() as conn:
        booked = conn.execute(
            """SELECT appointment_time FROM appointments
               WHERE doctor_id = ?
               AND appointment_date = ?
               AND status = 'Booked'""",
            (doctor_id, appointment_date)
        ).fetchall()

    booked_slots = {row[0] for row in booked}

    return [
        slot for slot in TIME_SLOTS
        if slot not in booked_slots
    ]


def create_appointment(name, doctor_id, date, time):
    """Create one appointment and return its ID, or None when the slot is taken."""
    try:
        with get_connection() as conn:
            cursor = conn.execute(
                """INSERT INTO appointments
                   (patient_name, doctor_id,
                    appointment_date, appointment_time)
                   VALUES (?, ?, ?, ?)""",
                (name, doctor_id, date, time)
            )

            return cursor.lastrowid

    except sqlite3.IntegrityError:
        return None


def get_patient_appointments(patient_name):
    """Get all active appointments for a patient."""
    with get_connection() as conn:
        return conn.execute(
            """SELECT id, patient_name, doctor_id,
                      appointment_date, appointment_time
               FROM appointments
               WHERE LOWER(patient_name) = LOWER(?)
               AND status = 'Booked'
               ORDER BY appointment_date DESC, appointment_time DESC""",
            (patient_name,)
        ).fetchall()


def cancel_appointment(appointment_id):
    """Cancel an appointment by marking it as cancelled. Release the slot"""
    try:
        with get_connection() as conn:
            conn.execute(
                """UPDATE appointments
                   SET status = 'Cancelled'
                   WHERE id = ?""",
                (appointment_id,)
            )
            return True
    except Exception:
        return False
