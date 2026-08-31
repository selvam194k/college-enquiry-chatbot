"""
College Enquiry Chatbot - AI-Based College Information Assistant
Backend Server & NLP Engine (Flask + Scikit-Learn TF-IDF + Cosine Similarity)
Includes Student & College Administration Authentication Portals & Management Dashboards.
"""

import os
import re
import json
from functools import wraps
import numpy as np
from flask import Flask, request, jsonify, render_template, redirect, url_for, session, flash, g
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import db

# Initialize Flask application
app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = os.environ.get("SECRET_KEY", "college-enquiry-ai-secret-key-2026")

# ==============================================================================
# CONFIGURATION
# ==============================================================================
DATASET_PATH = os.path.join(os.path.dirname(__file__), "data", "college_faq.json")
CONFIDENCE_THRESHOLD = 0.35  # Configurable threshold (0.0 to 1.0)
FALLBACK_MESSAGE = (
    "I'm sorry, I don't have information about that. "
    "Please contact the college administration office at "
    "admissions@apex-college.edu or call +91-1234567890."
)

# Common contraction expansion dictionary for text preprocessing
CONTRACTIONS = {
    r"\bwhat's\b": "what is",
    r"\bwho's\b": "who is",
    r"\bwhere's\b": "where is",
    r"\bhow's\b": "how is",
    r"\bit's\b": "it is",
    r"\bcan't\b": "cannot",
    r"\bdon't\b": "do not",
    r"\bwon't\b": "will not",
    r"\bi'm\b": "i am",
    r"\byou're\b": "you are",
    r"\bfee's\b": "fees",
    r"\bfees'\b": "fees"
}

# Educational Group Colleges Directory
COLLEGES_DIRECTORY = [
    {
        "id": "aiet",
        "name": "Apex Institute of Engineering & Technology",
        "short_name": "Apex Engineering (AIET)",
        "icon": "🏛️",
        "category": "Engineering & Technology",
        "accreditation": "Autonomous, NAAC 'A+', NBA Approved",
        "degrees": ["B.Tech (CSE, AI & DS, ECE, Mech, Civil)", "M.Tech", "Ph.D"],
        "fees_range": "Rs. 85,000 - Rs. 1,10,000 / year",
        "campus": "Sector 62 Campus, Tech Zone IV, Metro City",
        "highlights": "92% Placement, 44 LPA Highest Package, AI/ML Labs"
    },
    {
        "id": "zcmt",
        "name": "Zenith College of Management & Technology",
        "short_name": "Zenith Management (ZCMT)",
        "icon": "💼",
        "category": "Business & IT Studies",
        "accreditation": "AICTE Approved, NAAC 'A' Grade",
        "degrees": ["MBA (Finance, HR, Marketing, Analytics)", "MCA", "BBA", "BCA"],
        "fees_range": "Rs. 50,000 - Rs. 1,20,000 / year",
        "campus": "Knowledge Park II Campus, Metro City",
        "highlights": "Bloomberg Terminals, Dual Specializations, Top Corporate Ties"
    },
    {
        "id": "piphs",
        "name": "Pioneer Institute of Pharmacy & Health Sciences",
        "short_name": "Pioneer Pharmacy (PIPHS)",
        "icon": "💊",
        "category": "Pharmacy & Healthcare",
        "accreditation": "PCI (Pharmacy Council of India) & AICTE Approved",
        "degrees": ["B.Pharm (4 Years)", "D.Pharm (2 Years)", "M.Pharm", "B.Sc Nursing"],
        "fees_range": "Rs. 50,000 - Rs. 1,10,000 / year",
        "campus": "Health City Campus, Sector 45, Metro City",
        "highlights": "Pharmacology Labs, Medicinal Garden, Hospital Internship"
    },
    {
        "id": "hcacs",
        "name": "Horizon College of Arts, Commerce & Science",
        "short_name": "Horizon Arts & Science (HCACS)",
        "icon": "📚",
        "category": "Arts, Commerce & Sciences",
        "accreditation": "UGC Recognized, NAAC 'A' Grade",
        "degrees": ["B.Com (Hons)", "B.Sc Data Science", "B.Sc Biotech", "BA Journalism", "M.Sc"],
        "fees_range": "Rs. 35,000 - Rs. 60,000 / year",
        "campus": "University Enclave Campus, Metro City",
        "highlights": "Affordable Fees, Modern Media Labs, Industry Analytics Curriculum"
    },
    {
        "id": "agla",
        "name": "Apex Global Law Academy",
        "short_name": "Apex Law Academy (AGLA)",
        "icon": "⚖️",
        "category": "Legal Studies",
        "accreditation": "Bar Council of India (BCI) Approved",
        "degrees": ["5-Year BA LL.B (Hons)", "5-Year BBA LL.B", "3-Year LL.B", "1-Year LL.M"],
        "fees_range": "Rs. 60,000 - Rs. 80,000 / year",
        "campus": "Judicial Enclave, Sector 18, Metro City",
        "highlights": "State-of-the-art Moot Courts, Legal Aid Clinics, High Court Internships"
    }
]

COLLEGES_MAP = {c["id"]: c for c in COLLEGES_DIRECTORY}

# Domain lemmatization dictionary for accurate singular/plural & inflection matching
LEMMA_DICT = {
    "timings": "timing", "timing": "timing", "times": "time", "time": "time",
    "starts": "start", "starting": "start", "started": "start",
    "opens": "open", "opening": "open", "opened": "open",
    "closes": "close", "closing": "close", "closed": "close",
    "fees": "fee", "fee": "fee", "costs": "fee", "cost": "fee",
    "courses": "course", "course": "course", "degrees": "degree", "degree": "degree",
    "programs": "program", "program": "program", "programmes": "program",
    "facilities": "facility", "facility": "facility", "amenities": "facility",
    "hostels": "hostel", "hostel": "hostel", "rooms": "room", "room": "room",
    "admissions": "admission", "admission": "admission",
    "applies": "apply", "applying": "apply", "applied": "apply",
    "placements": "placement", "placement": "placement",
    "recruiters": "recruiter", "recruiter": "recruiter",
    "packages": "package", "package": "package",
    "salaries": "salary", "salary": "salary",
    "departments": "department", "department": "department",
    "branches": "branch", "branch": "branch",
    "exams": "exam", "exam": "exam", "examinations": "exam", "examination": "exam",
    "scholarships": "scholarship", "scholarship": "scholarship",
    "libraries": "library", "library": "library",
    "books": "book", "book": "book",
    "buses": "bus", "bus": "bus",
    "transports": "transport", "transport": "transport",
    "contacts": "contact", "contact": "contact",
    "numbers": "number", "number": "number",
    "emails": "email", "email": "email",
    "addresses": "address", "address": "address",
    "locations": "location", "location": "location",
    "names": "name", "name": "name",
    # Multi-college domain tokens
    "colleges": "college", "institutions": "college", "institutes": "college",
    "academies": "academy", "academy": "academy",
    "zenith": "zenith", "pioneer": "pioneer", "horizon": "horizon",
    "pharmacy": "pharmacy", "medical": "medical", "nursing": "nursing",
    "law": "law", "legal": "law", "commerce": "commerce", "arts": "art",
    "aiet": "aiet", "zcmt": "zcmt", "piphs": "piphs", "hcacs": "hcacs", "agla": "agla"
}


# ==============================================================================
# NLP CHATBOT ENGINE
# ==============================================================================
class CollegeChatbotEngine:
    """
    NLP Engine that loads college FAQ data, normalizes text, builds a TF-IDF
    vector space representation, and matches user queries using Cosine Similarity.
    Supports dynamic retraining when administrators modify the FAQ knowledge base.
    """

    def __init__(self, dataset_path: str, threshold: float = CONFIDENCE_THRESHOLD):
        self.dataset_path = dataset_path
        self.threshold = threshold
        self.faqs = []
        self.questions = []
        self.vectorizer = None
        self.tfidf_matrix = None
        self.load_dataset()
        self.train_model()

    @staticmethod
    def preprocess(text: str) -> str:
        """
        Preprocesses and normalizes raw text:
        - Lowercase conversion
        - Contraction expansion
        - Punctuation removal
        - Domain lemmatization & suffix reduction
        - Whitespace trimming
        """
        if not text:
            return ""
        text = text.lower().strip()

        # Expand contractions
        for pattern, replacement in CONTRACTIONS.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

        # Remove special characters and punctuation (preserve alphanumeric and spaces)
        text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

        # Domain lemmatization and word normalization
        words = text.split()
        normalized_words = []
        for w in words:
            if w in LEMMA_DICT:
                w = LEMMA_DICT[w]
            elif w.endswith("ies") and len(w) > 4:
                w = w[:-3] + "y"
            elif w.endswith("es") and len(w) > 4 and not w.endswith("fees"):
                w = w[:-2]
            elif w.endswith("s") and len(w) > 3 and not w.endswith("ss"):
                w = w[:-1]
            normalized_words.append(w)

        # Collapse multiple whitespaces into a single space
        return " ".join(normalized_words)

    def load_dataset(self):
        """Loads FAQ records from JSON file."""
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"FAQ dataset not found at: {self.dataset_path}")

        with open(self.dataset_path, "r", encoding="utf-8") as f:
            self.faqs = json.load(f)

        self.questions = [faq["question"] for faq in self.faqs]
        print(f"[NLP Engine] Loaded {len(self.faqs)} FAQ entries from {self.dataset_path}")

    def train_model(self):
        """
        Preprocesses questions and builds the TF-IDF feature matrix.
        Uses unigrams and bigrams with stop word filtering and sublinear TF scaling.
        """
        cleaned_questions = [self.preprocess(q) for q in self.questions]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            strip_accents="unicode"
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(cleaned_questions)
        print(f"[NLP Engine] TF-IDF vocabulary size: {len(self.vectorizer.vocabulary_)} features")

    def reload_dataset(self):
        """Reloads the dataset from JSON and retrains TF-IDF vector matrix in real-time."""
        self.load_dataset()
        self.train_model()
        print("[NLP Engine] Knowledge base and TF-IDF model successfully reloaded.")

    def handle_special_intents(self, clean_text: str):
        """
        Handles deterministic conversational intents like greetings, gratitude,
        and bot identity with direct, conversational responses.
        """
        # Greetings
        greeting_patterns = [
            r"^(hi|hello|hey|greetings|hola|namaste)$",
            r"^(good\s+(morning|afternoon|evening|day))$",
            r"^hey\s+there$"
        ]
        for pattern in greeting_patterns:
            if re.search(pattern, clean_text):
                return {
                    "answer": "Hello! Welcome to the College Information Assistant. "
                              "How can I help you today? You can ask about courses, "
                              "fees, admissions, hostel, placements, or facilities.",
                    "category": "Greetings",
                    "confidence": 1.0,
                    "matched_question": "Greeting Intent"
                }

        # Gratitude
        thank_patterns = [
            r"^(thanks|thank\s+you|thank\s+you\s+so\s+much|thanks\s+a\s+lot|thx)$",
            r"^thank\s+you\s+for.*"
        ]
        for pattern in thank_patterns:
            if re.search(pattern, clean_text):
                return {
                    "answer": "You're very welcome! If you have any more questions about our college, "
                              "feel free to ask. Best of luck with your academic journey!",
                    "category": "Gratitude",
                    "confidence": 1.0,
                    "matched_question": "Thanks Intent"
                }

        # Bot identity and capabilities
        identity_patterns = [
            r"^(who\s+are\s+you|what\s+is\s+your\s+name|tell\s+me\s+about\s+yourself)$",
            r"^(what\s+can\s+you\s+do|what\s+do\s+you\s+do|help|how\s+can\s+you\s+help)$"
        ]
        for pattern in identity_patterns:
            if re.search(pattern, clean_text):
                return {
                    "answer": "I am the College Enquiry Assistant, an AI chatbot created to help "
                              "students, parents, and visitors find accurate information regarding "
                              "courses, fee structure, admission criteria, departments, hostels, "
                              "transportation, and placements.",
                    "category": "General",
                    "confidence": 1.0,
                    "matched_question": "Bot Identity Intent"
                }

        # Farewell
        farewell_patterns = [
            r"^(bye|goodbye|see\s+you|see\s+ya|exit|quit)$"
        ]
        for pattern in farewell_patterns:
            if re.search(pattern, clean_text):
                return {
                    "answer": "Goodbye! Have a great day ahead. Feel free to return if you have more questions.",
                    "category": "General",
                    "confidence": 1.0,
                    "matched_question": "Farewell Intent"
                }

        return None

    def get_response(self, user_message: str) -> dict:
        """
        Main query handler:
        1. Preprocesses user query.
        2. Checks for special intent rules.
        3. Transforms query using TF-IDF vectorizer.
        4. Calculates Cosine Similarity with all dataset questions.
        5. Returns best match if confidence >= threshold, else polite fallback.
        """
        if not user_message or not user_message.strip():
            return {
                "answer": "Please type a question so I can assist you.",
                "category": "General",
                "confidence": 0.0,
                "matched_question": None
            }

        cleaned_query = self.preprocess(user_message)
        if not cleaned_query:
            return {
                "answer": "Please provide a valid question with letters or numbers.",
                "category": "General",
                "confidence": 0.0,
                "matched_question": None
            }

        # Check special rule-based intents first
        special_intent = self.handle_special_intents(cleaned_query)
        if special_intent:
            return special_intent

        # TF-IDF Vectorization of user query
        query_vector = self.vectorizer.transform([cleaned_query])

        # Cosine Similarity Calculation
        similarity_scores = cosine_similarity(query_vector, self.tfidf_matrix).flatten()

        best_index = int(np.argmax(similarity_scores))
        best_score = float(similarity_scores[best_index])

        # Confidence Threshold Check
        if best_score >= self.threshold:
            matched_faq = self.faqs[best_index]
            return {
                "answer": matched_faq["answer"],
                "category": matched_faq.get("category", "General"),
                "confidence": round(best_score, 2),
                "matched_question": matched_faq["question"]
            }
        else:
            return {
                "answer": FALLBACK_MESSAGE,
                "category": "Unknown",
                "confidence": round(best_score, 2),
                "matched_question": self.faqs[best_index]["question"] if best_score > 0 else None
            }


# Instantiate chatbot engine
chatbot_engine = CollegeChatbotEngine(DATASET_PATH, threshold=CONFIDENCE_THRESHOLD)


# ==============================================================================
# AUTHENTICATION & ACCESS CONTROL DECORATORS
# ==============================================================================

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("Please sign in to access your portal.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated_function


def student_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("Please sign in as a student to access the Student Portal.", "warning")
            return redirect(url_for("login", role="student"))
        if session.get("user_role") != "student":
            flash("Access denied. Student authorization required.", "danger")
            return redirect(url_for("index"))
        return f(*args, **kwargs)
    return decorated_function


def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("Please sign in with administrator credentials to access the College Admin Portal.", "warning")
            return redirect(url_for("login", role="college_admin"))
        if session.get("user_role") != "college_admin":
            flash("Access denied. College administrator authorization required.", "danger")
            return redirect(url_for("index"))
        return f(*args, **kwargs)
    return decorated_function


@app.context_processor
def inject_user_context():
    """Injects current logged-in user and college directory into all Jinja templates."""
    user = None
    if "user_id" in session:
        user = db.get_user_by_id(session["user_id"])
    return {
        "current_user": user,
        "colleges_directory": COLLEGES_DIRECTORY,
        "colleges_map": COLLEGES_MAP
    }


# ==============================================================================
# PUBLIC WEB & CHATBOT ROUTES
# ==============================================================================

@app.route("/")
def index():
    """Serves the main public chatbot web application interface."""
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    """
    POST endpoint for chatbot queries.
    Request body: {"message": "What is the BCA fee?"}
    Response: {
        "answer": "...",
        "category": "fees",
        "confidence": 0.82,
        "matched_question": "..."
    }
    """
    data = request.get_json(silent=True)
    if not data or "message" not in data:
        return jsonify({
            "error": "Bad Request. JSON payload must contain a 'message' key."
        }), 400

    user_message = data.get("message", "")
    response_data = chatbot_engine.get_response(user_message)

    # Log query for analytics
    user_id = session.get("user_id")
    user_name = session.get("user_name")
    role = session.get("user_role")
    db.log_query(
        query_text=user_message,
        matched_question=response_data.get("matched_question"),
        category=response_data.get("category"),
        confidence=response_data.get("confidence", 0.0),
        user_id=user_id,
        user_name=user_name,
        role=role
    )

    return jsonify(response_data), 200


@app.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint returning system status and model metadata."""
    return jsonify({
        "status": "running",
        "faqs_loaded": len(chatbot_engine.faqs),
        "model": "TF-IDF + Cosine Similarity",
        "confidence_threshold": chatbot_engine.threshold
    }), 200


@app.route("/api/categories", methods=["GET"])
def get_categories():
    """Returns all available FAQ categories."""
    categories = sorted(list(set(faq.get("category", "General") for faq in chatbot_engine.faqs)))
    return jsonify({
        "categories": categories,
        "total_categories": len(categories)
    }), 200


@app.route("/api/colleges", methods=["GET"])
def get_colleges():
    """Returns the directory of all educational group colleges with metadata."""
    return jsonify({
        "colleges": COLLEGES_DIRECTORY,
        "total_colleges": len(COLLEGES_DIRECTORY)
    }), 200


# ==============================================================================
# AUTHENTICATION ROUTES (LOGIN, REGISTER, LOGOUT)
# ==============================================================================

@app.route("/login", methods=["GET", "POST"])
def login():
    """Handles unified and tabbed login for both Students and College Administration."""
    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        role = request.form.get("role", "student")

        user, error = db.authenticate_user(email, password, role_expected=role)
        if error:
            flash(error, "danger")
            return render_template("login.html", active_role=role, email=email)

        # Set session
        session["user_id"] = user["id"]
        session["user_name"] = user["name"]
        session["user_email"] = user["email"]
        session["user_role"] = user["role"]
        session["college_id"] = user["college_id"]

        flash(f"Welcome back, {user['name']}!", "success")
        if user["role"] == "student":
            return redirect(url_for("student_dashboard"))
        else:
            return redirect(url_for("college_dashboard"))

    active_role = request.args.get("role", "student")
    return render_template("login.html", active_role=active_role)


@app.route("/register", methods=["GET", "POST"])
def register():
    """Handles new Student Registration."""
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")
        college_id = request.form.get("college_id", "aiet")
        student_id_or_dept = request.form.get("student_id_or_dept", "").strip()
        phone = request.form.get("phone", "").strip()

        if not name or not email or not password:
            flash("Please fill in all required fields.", "danger")
            return render_template("register.html")

        if password != confirm_password:
            flash("Passwords do not match. Please re-enter.", "danger")
            return render_template("register.html")

        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "danger")
            return render_template("register.html")

        user, error = db.create_user(
            name=name,
            email=email,
            password=password,
            role="student",
            college_id=college_id,
            student_id_or_dept=student_id_or_dept,
            phone=phone
        )

        if error:
            flash(error, "danger")
            return render_template("register.html")

        # Automatically log in the new student
        session["user_id"] = user["id"]
        session["user_name"] = user["name"]
        session["user_email"] = user["email"]
        session["user_role"] = user["role"]
        session["college_id"] = user["college_id"]

        flash("Student account created successfully! Welcome to the Student Portal.", "success")
        return redirect(url_for("student_dashboard"))

    return render_template("register.html")


@app.route("/logout")
def logout():
    """Clears user session and logs out."""
    session.clear()
    flash("You have been signed out successfully.", "info")
    return redirect(url_for("index"))


# ==============================================================================
# STUDENT PORTAL & DASHBOARD
# ==============================================================================

@app.route("/student/dashboard")
@student_required
def student_dashboard():
    """Serves the student portal with personalized chatbot, inquiries, notices, and college info."""
    student_id = session["user_id"]
    student = db.get_user_by_id(student_id)
    student_college = COLLEGES_MAP.get(student["college_id"], COLLEGES_DIRECTORY[0])
    
    inquiries = db.get_student_inquiries(student_id)
    announcements = db.get_announcements(student["college_id"])

    return render_template(
        "student_dashboard.html",
        student=student,
        student_college=student_college,
        inquiries=inquiries,
        announcements=announcements
    )


@app.route("/api/student/inquiries", methods=["GET", "POST"])
@student_required
def student_inquiries_api():
    """Allows student to submit a new inquiry or fetch their inquiries via API."""
    student_id = session["user_id"]
    student = db.get_user_by_id(student_id)

    if request.method == "POST":
        # Supports JSON or Form payload
        if request.is_json:
            data = request.get_json()
            subject = data.get("subject", "")
            message = data.get("message", "")
            category = data.get("category", "General")
            college_id = data.get("college_id", student["college_id"])
        else:
            subject = request.form.get("subject", "")
            message = request.form.get("message", "")
            category = request.form.get("category", "General")
            college_id = request.form.get("college_id", student["college_id"])

        if not subject.strip() or not message.strip():
            if request.is_json:
                return jsonify({"error": "Subject and message are required."}), 400
            flash("Subject and message are required.", "danger")
            return redirect(url_for("student_dashboard"))

        inquiry_id = db.create_inquiry(
            student_id=student_id,
            student_name=student["name"],
            student_email=student["email"],
            college_id=college_id,
            subject=subject,
            message=message,
            category=category
        )

        if request.is_json:
            return jsonify({"success": True, "inquiry_id": inquiry_id, "message": "Inquiry submitted successfully."}), 201
        
        flash("Your enquiry has been submitted to the college administration. You will receive a response here.", "success")
        return redirect(url_for("student_dashboard"))

    inquiries = db.get_student_inquiries(student_id)
    return jsonify({"inquiries": inquiries}), 200


# ==============================================================================
# COLLEGE ADMINISTRATION PORTAL & DASHBOARD
# ==============================================================================

@app.route("/college/dashboard")
@app.route("/admin/dashboard")
@admin_required
def college_dashboard():
    """Serves the College Admin management portal."""
    admin_id = session["user_id"]
    admin = db.get_user_by_id(admin_id)
    admin_college = COLLEGES_MAP.get(admin["college_id"], COLLEGES_DIRECTORY[0])

    inquiries = db.get_college_inquiries(college_id=admin["college_id"])
    announcements = db.get_announcements(college_id=admin["college_id"])
    students = db.get_students_list(college_id=admin["college_id"])
    analytics = db.get_admin_analytics(college_id=admin["college_id"])

    return render_template(
        "college_dashboard.html",
        admin=admin,
        admin_college=admin_college,
        inquiries=inquiries,
        announcements=announcements,
        students=students,
        analytics=analytics,
        faqs=chatbot_engine.faqs
    )


@app.route("/api/admin/inquiries", methods=["GET"])
@admin_required
def admin_inquiries_api():
    """Returns inquiries for the admin."""
    college_id = session.get("college_id", "all")
    status_filter = request.args.get("status")
    inquiries = db.get_college_inquiries(college_id=college_id, status_filter=status_filter)
    return jsonify({"inquiries": inquiries, "total": len(inquiries)}), 200


@app.route("/api/admin/inquiries/<int:inquiry_id>/reply", methods=["POST"])
@admin_required
def admin_reply_inquiry(inquiry_id):
    """Submits an official reply to a student inquiry."""
    admin_name = session.get("user_name", "College Administration")
    
    if request.is_json:
        data = request.get_json()
        response_text = data.get("response", "")
        status = data.get("status", "resolved")
    else:
        response_text = request.form.get("response", "")
        status = request.form.get("status", "resolved")

    if not response_text.strip():
        if request.is_json:
            return jsonify({"error": "Response text cannot be empty."}), 400
        flash("Response text cannot be empty.", "danger")
        return redirect(url_for("college_dashboard"))

    success = db.reply_to_inquiry(inquiry_id, admin_name, response_text, status)
    if not success:
        if request.is_json:
            return jsonify({"error": "Inquiry not found."}), 404
        flash("Inquiry not found.", "danger")
        return redirect(url_for("college_dashboard"))

    if request.is_json:
        return jsonify({"success": True, "message": "Reply sent successfully."}), 200
    
    flash("Reply sent to student successfully.", "success")
    return redirect(url_for("college_dashboard"))


@app.route("/api/admin/faqs", methods=["GET", "POST"])
@admin_required
def admin_faqs_api():
    """
    GET: Returns all FAQs in the dataset.
    POST: Adds a new FAQ entry to college_faq.json and dynamically retrains the NLP model.
    """
    if request.method == "POST":
        data = request.get_json(silent=True) or request.form
        question = data.get("question", "").strip()
        answer = data.get("answer", "").strip()
        category = data.get("category", "General").strip()

        if not question or not answer:
            return jsonify({"error": "Both question and answer are required."}), 400

        # Load existing FAQs
        with open(DATASET_PATH, "r", encoding="utf-8") as f:
            faqs = json.load(f)

        new_id = max([faq.get("id", 0) for faq in faqs], default=0) + 1
        new_faq = {
            "id": new_id,
            "category": category,
            "question": question,
            "answer": answer
        }
        faqs.append(new_faq)

        # Save to JSON
        with open(DATASET_PATH, "w", encoding="utf-8") as f:
            json.dump(faqs, f, indent=2, ensure_ascii=False)

        # Dynamic reload of NLP Model
        chatbot_engine.reload_dataset()

        return jsonify({
            "success": True,
            "message": "FAQ added and AI Model retrained successfully.",
            "faq": new_faq,
            "total_faqs": len(chatbot_engine.faqs)
        }), 201

    return jsonify({"faqs": chatbot_engine.faqs, "total_faqs": len(chatbot_engine.faqs)}), 200


@app.route("/api/admin/faqs/<int:faq_id>", methods=["PUT", "DELETE"])
@admin_required
def admin_faq_modify(faq_id):
    """
    PUT: Updates an existing FAQ and retrains NLP model.
    DELETE: Deletes an FAQ and retrains NLP model.
    """
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        faqs = json.load(f)

    faq_index = next((i for i, f in enumerate(faqs) if f.get("id") == faq_id), None)
    if faq_index is None:
        return jsonify({"error": f"FAQ with ID {faq_id} not found."}), 404

    if request.method == "DELETE":
        deleted = faqs.pop(faq_index)
        with open(DATASET_PATH, "w", encoding="utf-8") as f:
            json.dump(faqs, f, indent=2, ensure_ascii=False)

        chatbot_engine.reload_dataset()
        return jsonify({
            "success": True,
            "message": f"FAQ #{faq_id} deleted and AI Model retrained.",
            "deleted_faq": deleted,
            "total_faqs": len(chatbot_engine.faqs)
        }), 200

    if request.method == "PUT":
        data = request.get_json(silent=True) or request.form
        question = data.get("question", "").strip()
        answer = data.get("answer", "").strip()
        category = data.get("category", "").strip()

        if question:
            faqs[faq_index]["question"] = question
        if answer:
            faqs[faq_index]["answer"] = answer
        if category:
            faqs[faq_index]["category"] = category

        with open(DATASET_PATH, "w", encoding="utf-8") as f:
            json.dump(faqs, f, indent=2, ensure_ascii=False)

        chatbot_engine.reload_dataset()
        return jsonify({
            "success": True,
            "message": f"FAQ #{faq_id} updated and AI Model retrained.",
            "faq": faqs[faq_index]
        }), 200


@app.route("/api/admin/announcements", methods=["POST"])
@admin_required
def admin_create_announcement():
    """Publishes a new announcement to the college notice board."""
    admin = db.get_user_by_id(session["user_id"])
    
    if request.is_json:
        data = request.get_json()
        title = data.get("title", "")
        content = data.get("content", "")
        priority = data.get("priority", "normal")
        college_id = data.get("college_id", admin["college_id"])
    else:
        title = request.form.get("title", "")
        content = request.form.get("content", "")
        priority = request.form.get("priority", "normal")
        college_id = request.form.get("college_id", admin["college_id"])

    if not title.strip() or not content.strip():
        if request.is_json:
            return jsonify({"error": "Title and content are required."}), 400
        flash("Title and content are required.", "danger")
        return redirect(url_for("college_dashboard"))

    notice_id = db.create_announcement(
        college_id=college_id,
        title=title,
        content=content,
        author=admin["name"],
        priority=priority
    )

    if request.is_json:
        return jsonify({"success": True, "notice_id": notice_id, "message": "Notice published successfully."}), 201

    flash("Announcement published successfully to the notice board.", "success")
    return redirect(url_for("college_dashboard"))


@app.route("/api/admin/announcements/<int:announcement_id>", methods=["DELETE"])
@admin_required
def admin_delete_announcement(announcement_id):
    """Deletes an announcement."""
    success = db.delete_announcement(announcement_id)
    if success:
        return jsonify({"success": True, "message": "Notice deleted successfully."}), 200
    return jsonify({"error": "Notice not found."}), 404


@app.route("/api/admin/analytics", methods=["GET"])
@admin_required
def admin_analytics_api():
    """Returns analytics data for the admin portal."""
    college_id = session.get("college_id", "all")
    analytics = db.get_admin_analytics(college_id=college_id)
    return jsonify(analytics), 200


# ==============================================================================
# MAIN EXECUTION ENTRY POINT
# ==============================================================================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"[*] Starting College Enquiry Chatbot & Auth Server on http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=True)
