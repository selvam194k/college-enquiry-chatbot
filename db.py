"""
Database Management & Authentication Layer
Uses SQLite for persistent storage of users, student inquiries, announcements, and query logs.
Pre-seeds default student and college admin demo accounts on initialization.
"""

import os
import sqlite3
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "college_portal.db")


def get_db_connection():
    """Returns a SQLite connection with dict-like row access."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initializes database schema and seeds initial demo data."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = get_db_connection()
    cursor = conn.cursor()

    # 1. Users Table (Students & College Admins)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('student', 'college_admin')),
            college_id TEXT NOT NULL,
            student_id_or_dept TEXT,
            phone TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # 2. Student Inquiries / Support Tickets Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS inquiries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            student_name TEXT NOT NULL,
            student_email TEXT NOT NULL,
            college_id TEXT NOT NULL,
            subject TEXT NOT NULL,
            message TEXT NOT NULL,
            category TEXT DEFAULT 'General',
            status TEXT DEFAULT 'pending' CHECK(status IN ('pending', 'in_progress', 'resolved')),
            admin_response TEXT,
            admin_name TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (student_id) REFERENCES users(id)
        )
    """)

    # 3. College Announcements / Notice Board Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS announcements (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            college_id TEXT NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            author TEXT NOT NULL,
            priority TEXT DEFAULT 'normal' CHECK(priority IN ('normal', 'important', 'urgent')),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # 4. Chatbot Query Logs Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS query_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            user_name TEXT,
            role TEXT,
            query_text TEXT NOT NULL,
            matched_question TEXT,
            category TEXT,
            confidence REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()

    # Seed Default Accounts if not present
    seed_default_data(cursor, conn)

    conn.close()
    print(f"[Database] SQLite database initialized successfully at: {DB_PATH}")


def seed_default_data(cursor, conn):
    """Seeds default student, admin accounts, notices, and sample inquiry."""
    # Check if admin exists
    cursor.execute("SELECT id FROM users WHERE email = ?", ("admin@apex.edu",))
    admin_row = cursor.fetchone()
    if not admin_row:
        admin_pwd = generate_password_hash("admin123")
        cursor.execute("""
            INSERT INTO users (name, email, password_hash, role, college_id, student_id_or_dept, phone)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            "Dr. Rajesh Verma",
            "admin@apex.edu",
            admin_pwd,
            "college_admin",
            "aiet",
            "Academic Administration & Admissions",
            "+91-9876543210"
        ))

    # Check if demo student exists
    cursor.execute("SELECT id FROM users WHERE email = ?", ("student@apex.edu",))
    student_row = cursor.fetchone()
    student_id = None
    if not student_row:
        student_pwd = generate_password_hash("student123")
        cursor.execute("""
            INSERT INTO users (name, email, password_hash, role, college_id, student_id_or_dept, phone)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            "Aarav Sharma",
            "student@apex.edu",
            student_pwd,
            "student",
            "aiet",
            "APEX2026-CS104",
            "+91-9123456780"
        ))
        student_id = cursor.lastrowid
    else:
        student_id = student_row["id"]

    # Seed Announcements if empty
    cursor.execute("SELECT COUNT(*) as count FROM announcements")
    if cursor.fetchone()["count"] == 0:
        cursor.execute("""
            INSERT INTO announcements (college_id, title, content, author, priority)
            VALUES (?, ?, ?, ?, ?)
        """, (
            "aiet",
            "Commencement of Odd Semester Registration (2026-27)",
            "All registered undergraduate and postgraduate students are requested to complete their semester course registration through the academic ERP portal before September 15, 2026.",
            "Dean of Academic Affairs",
            "important"
        ))
        cursor.execute("""
            INSERT INTO announcements (college_id, title, content, author, priority)
            VALUES (?, ?, ?, ?, ?)
        """, (
            "aiet",
            "Campus Placement Drive 2026 – Top Tier Companies Visiting Next Week",
            "The Department of Training & Placement is organizing on-campus recruitment for final-year engineering and management students. Please ensure your resumes are updated.",
            "Head of Placements",
            "urgent"
        ))
        cursor.execute("""
            INSERT INTO announcements (college_id, title, content, author, priority)
            VALUES (?, ?, ?, ?, ?)
        """, (
            "all",
            "Annual Technical & Cultural Fest - 'AURA 2026'",
            "Apex Educational Group invites all students across our five campuses to participate in AURA 2026 hackathons, robotics challenges, coding wars, and cultural night.",
            "Student Welfare Council",
            "normal"
        ))

    # Seed Sample Inquiry if empty
    cursor.execute("SELECT COUNT(*) as count FROM inquiries")
    if cursor.fetchone()["count"] == 0 and student_id:
        cursor.execute("""
            INSERT INTO inquiries (student_id, student_name, student_email, college_id, subject, message, category, status, admin_response, admin_name)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            student_id,
            "Aarav Sharma",
            "student@apex.edu",
            "aiet",
            "Scholarship verification for Merit-cum-Means scheme",
            "Respected Admin, I have submitted my semester 1 grade card and income certificate for the 25% merit fee concession. Could you please confirm if the documents are verified?",
            "Scholarships",
            "resolved",
            "Hello Aarav, your documents have been verified and approved by the scholarship committee. The 25% fee adjustment will reflect in your next semester fee receipt.",
            "Dr. Rajesh Verma (Admissions Officer)"
        ))

    conn.commit()


# ==============================================================================
# USER AUTHENTICATION & MANAGEMENT HELPERS
# ==============================================================================

def create_user(name, email, password, role, college_id, student_id_or_dept="", phone=""):
    """Creates a new user record. Returns (user_dict, None) on success or (None, error_msg)."""
    email_clean = email.strip().lower()
    conn = get_db_connection()
    cursor = conn.cursor()

    try:
        password_hash = generate_password_hash(password)
        cursor.execute("""
            INSERT INTO users (name, email, password_hash, role, college_id, student_id_or_dept, phone)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (name.strip(), email_clean, password_hash, role, college_id, student_id_or_dept.strip(), phone.strip()))
        conn.commit()
        user_id = cursor.lastrowid
        cursor.execute("SELECT id, name, email, role, college_id, student_id_or_dept, phone, created_at FROM users WHERE id = ?", (user_id,))
        user = dict(cursor.fetchone())
        return user, None
    except sqlite3.IntegrityError:
        return None, "An account with this email address already exists."
    except Exception as e:
        return None, str(e)
    finally:
        conn.close()


def authenticate_user(email, password, role_expected=None):
    """
    Authenticates user with email and password.
    Optional role_expected check ('student' or 'college_admin').
    Returns (user_dict, None) or (None, error_msg).
    """
    email_clean = email.strip().lower()
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM users WHERE email = ?", (email_clean,))
    user = cursor.fetchone()
    conn.close()

    if not user:
        return None, "Invalid email or password."

    if not check_password_hash(user["password_hash"], password):
        return None, "Invalid email or password."

    if role_expected and user["role"] != role_expected:
        role_label = "Student" if role_expected == "student" else "College Admin / Staff"
        return None, f"This account is not registered as a {role_label}."

    user_dict = dict(user)
    user_dict.pop("password_hash", None)
    return user_dict, None


def get_user_by_id(user_id):
    """Retrieves user info by ID without password hash."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, email, role, college_id, student_id_or_dept, phone, created_at FROM users WHERE id = ?", (user_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


# ==============================================================================
# INQUIRIES / SUPPORT TICKETS HELPERS
# ==============================================================================

def create_inquiry(student_id, student_name, student_email, college_id, subject, message, category="General"):
    """Submits a new inquiry/ticket from a student."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO inquiries (student_id, student_name, student_email, college_id, subject, message, category)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (student_id, student_name, student_email, college_id, subject.strip(), message.strip(), category))
    conn.commit()
    inquiry_id = cursor.lastrowid
    conn.close()
    return inquiry_id


def get_student_inquiries(student_id):
    """Gets all inquiries created by a specific student."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM inquiries WHERE student_id = ? ORDER BY created_at DESC", (student_id,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_college_inquiries(college_id=None, status_filter=None):
    """Gets inquiries for college admin, optionally filtered by college_id and status."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    query = "SELECT * FROM inquiries WHERE 1=1"
    params = []

    if college_id and college_id != "all":
        query += " AND (college_id = ? OR college_id = 'all')"
        params.append(college_id)

    if status_filter and status_filter != "all":
        query += " AND status = ?"
        params.append(status_filter)

    query += " ORDER BY created_at DESC"
    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def reply_to_inquiry(inquiry_id, admin_name, response_text, new_status="resolved"):
    """Updates an inquiry with admin response and sets status."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE inquiries
        SET admin_response = ?, admin_name = ?, status = ?, updated_at = CURRENT_TIMESTAMP
        WHERE id = ?
    """, (response_text.strip(), admin_name.strip(), new_status, inquiry_id))
    conn.commit()
    affected = cursor.rowcount
    conn.close()
    return affected > 0


# ==============================================================================
# ANNOUNCEMENTS / NOTICE BOARD HELPERS
# ==============================================================================

def get_announcements(college_id=None):
    """Gets announcements visible to college or all colleges."""
    conn = get_db_connection()
    cursor = conn.cursor()
    if college_id and college_id != "all":
        cursor.execute("""
            SELECT * FROM announcements 
            WHERE college_id = ? OR college_id = 'all'
            ORDER BY created_at DESC
        """, (college_id,))
    else:
        cursor.execute("SELECT * FROM announcements ORDER BY created_at DESC")
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def create_announcement(college_id, title, content, author, priority="normal"):
    """Creates a new notice/announcement."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO announcements (college_id, title, content, author, priority)
        VALUES (?, ?, ?, ?, ?)
    """, (college_id, title.strip(), content.strip(), author.strip(), priority))
    conn.commit()
    notice_id = cursor.lastrowid
    conn.close()
    return notice_id


def delete_announcement(announcement_id):
    """Deletes an announcement by ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM announcements WHERE id = ?", (announcement_id,))
    conn.commit()
    affected = cursor.rowcount
    conn.close()
    return affected > 0


# ==============================================================================
# CHAT QUERY LOGGING & ANALYTICS HELPERS
# ==============================================================================

def log_query(query_text, matched_question, category, confidence, user_id=None, user_name=None, role=None):
    """Logs a chatbot query for analytics and system optimization."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO query_logs (user_id, user_name, role, query_text, matched_question, category, confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (user_id, user_name, role, query_text, matched_question, category, confidence))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[Log Error] Failed to log query: {e}")


def get_admin_analytics(college_id=None):
    """Returns aggregated stats for the College Admin Dashboard."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # Total chatbot queries logged
    cursor.execute("SELECT COUNT(*) as total_queries, AVG(confidence) as avg_confidence FROM query_logs")
    query_stats = cursor.fetchone()
    total_queries = query_stats["total_queries"] if query_stats else 0
    avg_confidence = round(query_stats["avg_confidence"] or 0.85, 2)

    # Inquiries summary
    if college_id and college_id != "all":
        cursor.execute("SELECT COUNT(*) as count FROM inquiries WHERE college_id = ? OR college_id = 'all'", (college_id,))
        total_inquiries = cursor.fetchone()["count"]
        cursor.execute("SELECT COUNT(*) as count FROM inquiries WHERE (college_id = ? OR college_id = 'all') AND status = 'pending'", (college_id,))
        pending_inquiries = cursor.fetchone()["count"]
        cursor.execute("SELECT COUNT(*) as count FROM inquiries WHERE (college_id = ? OR college_id = 'all') AND status = 'resolved'", (college_id,))
        resolved_inquiries = cursor.fetchone()["count"]
    else:
        cursor.execute("SELECT COUNT(*) as count FROM inquiries")
        total_inquiries = cursor.fetchone()["count"]
        cursor.execute("SELECT COUNT(*) as count FROM inquiries WHERE status = 'pending'")
        pending_inquiries = cursor.fetchone()["count"]
        cursor.execute("SELECT COUNT(*) as count FROM inquiries WHERE status = 'resolved'")
        resolved_inquiries = cursor.fetchone()["count"]

    # Active notices
    cursor.execute("SELECT COUNT(*) as count FROM announcements")
    active_notices = cursor.fetchone()["count"]

    # Registered students count
    cursor.execute("SELECT COUNT(*) as count FROM users WHERE role = 'student'")
    total_students = cursor.fetchone()["count"]

    # Top asked categories in chat
    cursor.execute("""
        SELECT category, COUNT(*) as count 
        FROM query_logs 
        WHERE category IS NOT NULL AND category != ''
        GROUP BY category 
        ORDER BY count DESC 
        LIMIT 5
    """)
    top_categories = [dict(r) for r in cursor.fetchall()]

    # Recent queries
    cursor.execute("""
        SELECT * FROM query_logs 
        ORDER BY created_at DESC 
        LIMIT 10
    """)
    recent_queries = [dict(r) for r in cursor.fetchall()]

    conn.close()

    return {
        "total_queries": total_queries,
        "avg_confidence": avg_confidence,
        "total_inquiries": total_inquiries,
        "pending_inquiries": pending_inquiries,
        "resolved_inquiries": resolved_inquiries,
        "active_notices": active_notices,
        "total_students": total_students,
        "top_categories": top_categories,
        "recent_queries": recent_queries
    }


def get_students_list(college_id=None):
    """Returns list of registered students for the admin roster."""
    conn = get_db_connection()
    cursor = conn.cursor()
    if college_id and college_id != "all":
        cursor.execute("""
            SELECT id, name, email, college_id, student_id_or_dept, phone, created_at 
            FROM users 
            WHERE role = 'student' AND college_id = ?
            ORDER BY created_at DESC
        """, (college_id,))
    else:
        cursor.execute("""
            SELECT id, name, email, college_id, student_id_or_dept, phone, created_at 
            FROM users 
            WHERE role = 'student'
            ORDER BY created_at DESC
        """)
    students = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return students


# Initialize on module load
init_db()
