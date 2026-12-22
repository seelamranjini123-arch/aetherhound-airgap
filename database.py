
import sqlite3
from datetime import datetime

DB_NAME = "aetherhound.db"


def initialize_db():
    """Create the detection history table if it does not exist."""

    connection = sqlite3.connect(DB_NAME)
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detection_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            source TEXT NOT NULL,
            status TEXT NOT NULL,
            anomaly_score REAL,
            main_feature TEXT
        )
    """)

    connection.commit()
    connection.close()


def save_detection(source, status, anomaly_score, main_feature):
    """Save one detection result into the database."""

    connection = sqlite3.connect(DB_NAME)
    cursor = connection.cursor()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute("""
        INSERT INTO detection_history
        (timestamp, source, status, anomaly_score, main_feature)
        VALUES (?, ?, ?, ?, ?)
    """, (timestamp, source, status, anomaly_score, main_feature))

    connection.commit()
    connection.close()


def get_history():
    """Retrieve all saved detection records."""

    connection = sqlite3.connect(DB_NAME)
    cursor = connection.cursor()

    cursor.execute("""
        SELECT id, timestamp, source, status,
               anomaly_score, main_feature
        FROM detection_history
        ORDER BY id DESC
    """)

    records = cursor.fetchall()
    connection.close()

    return records


def clear_history():
    """Delete all detection history records."""

    connection = sqlite3.connect(DB_NAME)
    cursor = connection.cursor()

    cursor.execute("DELETE FROM detection_history")

    connection.commit()
    connection.close()

