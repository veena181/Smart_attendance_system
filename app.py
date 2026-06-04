import streamlit as st
import pandas as pd
import sqlite3
from datetime import datetime
import cv2
import numpy as np
import torch
import os

from facenet_pytorch import InceptionResnetV1

# ======================================
# PAGE CONFIG
# ======================================

st.set_page_config(
    page_title="Smart Attendance Dashboard",
    layout="wide"
)

st.title("📸 Smart Attendance Dashboard ")

# ======================================
# SQLITE DATABASE
# ======================================

conn = sqlite3.connect(
    "attendance.db",
    check_same_thread=False
)

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS attendance(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    date TEXT,
    time TEXT
)
""")

conn.commit()

# ======================================
# LOAD DATABASE DATA
# ======================================

df = pd.read_sql_query(
    "SELECT * FROM attendance",
    conn
)

if not df.empty:

    df['date'] = pd.to_datetime(df['date'])

# ======================================
# LOAD AI FACE MODEL
# ======================================

model = InceptionResnetV1(
    pretrained='vggface2'
).eval()

# ======================================
# LOAD KNOWN FACES
# ======================================

def load_faces():

    embeddings = []
    names = []

    folder = "known_faces"

    if not os.path.exists(folder):

        st.error(
            "known_faces folder not found"
        )

        return embeddings, names

    for file in os.listdir(folder):

        path = os.path.join(folder, file)

        if not os.path.isfile(path):
            continue

        img = cv2.imread(path)

        if img is None:
            continue

        try:

            img = cv2.resize(
                img,
                (160, 160)
            )

            img = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2RGB
            )

            img = np.transpose(
                img,
                (2, 0, 1)
            )

            img = np.expand_dims(
                img,
                axis=0
            )

            img = (
                img / 255.
            ).astype(np.float32)

            emb = model(
                torch.tensor(img)
            ).detach().numpy()[0]

            embeddings.append(emb)

            names.append(
                os.path.splitext(file)[0]
            )

        except:
            pass

    return embeddings, names

known_embeddings, known_names = load_faces()

# ======================================
# FACE RECOGNITION FUNCTION
# ======================================

def recognize(face_emb):

    min_dist = float("inf")

    name = "Unknown"

    for i, emb in enumerate(known_embeddings):

        dist = np.linalg.norm(
            face_emb - emb
        )

        # Increase threshold if needed
        if dist < min_dist and dist < 1.0:

            min_dist = dist

            name = known_names[i]

    return name

# ======================================
# MARK ATTENDANCE
# ======================================

def mark_attendance(name):

    today = str(datetime.today().date())

    cursor.execute(
        """
        SELECT * FROM attendance
        WHERE name=? AND date=?
        """,
        (name, today)
    )

    data = cursor.fetchone()

    if data is None:

        current_time = datetime.now().strftime(
            "%H:%M:%S"
        )

        cursor.execute(
            """
            INSERT INTO attendance
            (name, date, time)
            VALUES (?, ?, ?)
            """,
            (
                name,
                today,
                current_time
            )
        )

        conn.commit()

        st.success(
            f"✅ Attendance marked for {name}"
        )

# ======================================
# SIDEBAR MENU
# ======================================

menu = st.sidebar.selectbox(
    "Select Option",
    [
        "Daily Attendance",
        "Monthly Analytics",
        "Person-wise Count",
        "Alerts",
        "Live Camera"
    ]
)

# ======================================
# DAILY ATTENDANCE
# ======================================

if menu == "Daily Attendance":

    st.subheader(
        "📅 Daily Attendance"
    )

    if df.empty:

        st.warning(
            "No attendance records found"
        )

    else:

        selected_date = st.date_input(
            "Select Date",
            datetime.today().date()
        )

        filtered = df[
            df['date'].dt.date == selected_date
        ]

        st.dataframe(filtered)

        st.write(
            f"Total Present: {len(filtered)}"
        )

# ======================================
# MONTHLY ANALYTICS
# ======================================

elif menu == "Monthly Analytics":

    st.subheader(
        "📈 Monthly Analytics"
    )

    if df.empty:

        st.warning(
            "No attendance data"
        )

    else:

        df['month'] = df['date'].dt.month

        monthly = df.groupby(
            'month'
        ).size()

        st.line_chart(monthly)

# ======================================
# PERSON-WISE COUNT
# ======================================

elif menu == "Person-wise Count":

    st.subheader(
        "👤 Person-wise Attendance"
    )

    if df.empty:

        st.warning(
            "No attendance data"
        )

    else:

        person_count = df.groupby(
            'name'
        ).size().sort_values(
            ascending=False
        )

        st.bar_chart(person_count)

# ======================================
# ALERTS
# ======================================

elif menu == "Alerts":

    st.subheader(
        "🚨 Alerts"
    )

    if df.empty:

        st.warning(
            "No attendance data"
        )

    else:

        threshold = st.slider(
            "Minimum Attendance Days",
            1,
            30,
            5
        )

        current_month = datetime.now().month

        monthly_data = df[
            df['date'].dt.month == current_month
        ]

        counts = monthly_data.groupby(
            'name'
        ).size()

        low_attendance = counts[
            counts < threshold
        ]

        st.write(
            "⚠️ Low Attendance Students"
        )

        st.dataframe(low_attendance)

# ======================================
# LIVE CAMERA
# ======================================

elif menu == "Live Camera":

    st.subheader(
        "📷 Live Face Recognition"
    )

    run = st.checkbox(
        "Start Camera"
    )

    FRAME_WINDOW = st.image([])

    camera = cv2.VideoCapture(0)

    while run:

        ret, frame = camera.read()

        if not ret:

            st.error(
                "Camera not working"
            )

            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

        faces = face_detector.detectMultiScale(
            gray,
            1.3,
            5
        )

        for (x, y, w, h) in faces:

            face = frame[
                y:y+h,
                x:x+w
            ]

            try:

                face = cv2.resize(
                    face,
                    (160, 160)
                )

                face = cv2.cvtColor(
                    face,
                    cv2.COLOR_BGR2RGB
                )

                face = np.transpose(
                    face,
                    (2, 0, 1)
                )

                face = np.expand_dims(
                    face,
                    axis=0
                )

                face = (
                    face / 255.
                ).astype(np.float32)

                emb = model(
                    torch.tensor(face)
                ).detach().numpy()[0]

                name = recognize(emb)

                if name != "Unknown":

                    mark_attendance(name)

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x+w, y+h),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    name,
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

            except:
                pass

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        FRAME_WINDOW.image(frame)

    camera.release()

# ======================================
# CLOSE DATABASE
# ======================================

conn.close()
