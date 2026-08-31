"""
Automated Test Suite for College Enquiry Chatbot & Authentication Portals
Tests NLP Model, Text Preprocessing, Cosine Similarity, Flask REST API Endpoints,
Student & College Admin Authentication, Inquiries Helpdesk, and Dynamic FAQ Management.
"""

import unittest
import json
import os
import db
from app import app, chatbot_engine, CollegeChatbotEngine, CONFIDENCE_THRESHOLD, FALLBACK_MESSAGE


class TestCollegeChatbot(unittest.TestCase):
    """Unit and Integration Tests for the College Enquiry Chatbot & Authentication Portals."""

    @classmethod
    def setUpClass(cls):
        """Set up Flask test client, database, and ensure model is initialized."""
        app.config["TESTING"] = True
        app.config["SECRET_KEY"] = "test-secret-key-12345"
        cls.engine = chatbot_engine
        db.init_db()

    def setUp(self):
        """Reset test client per test for clean session isolation."""
        self.client = app.test_client()

    # --------------------------------------------------------------------------
    # 1. Dataset Tests
    # --------------------------------------------------------------------------
    def test_dataset_size_and_structure(self):
        """Ensure dataset exists, contains at least 100 entries, and has valid schema."""
        self.assertGreaterEqual(len(self.engine.faqs), 100, "Dataset should have at least 100 FAQ entries.")
        required_keys = {"id", "category", "question", "answer"}
        
        categories = set()
        for faq in self.engine.faqs:
            self.assertTrue(required_keys.issubset(faq.keys()), f"FAQ missing required keys: {faq}")
            self.assertTrue(len(faq["question"].strip()) > 0, "Question should not be empty.")
            self.assertTrue(len(faq["answer"].strip()) > 0, "Answer should not be empty.")
            categories.add(faq["category"])

        # Check that major required categories are present
        expected_categories = {
            "College", "Admission", "Courses", "Fees", "Departments",
            "Faculty", "Library", "Hostel", "Transport", "Placement",
            "Examination", "Scholarships", "Facilities", "Clubs", "Contact"
        }
        for cat in expected_categories:
            self.assertIn(cat, categories, f"Category '{cat}' should exist in the dataset.")

    # --------------------------------------------------------------------------
    # 2. Text Preprocessing Tests
    # --------------------------------------------------------------------------
    def test_preprocessing(self):
        """Test normalization, lowercase conversion, punctuation removal, and contraction handling."""
        raw_text = "What's the B.Tech fee structure, and how's admission done?!"
        cleaned = CollegeChatbotEngine.preprocess(raw_text)
        self.assertEqual(cleaned, "what is the b tech fee structure and how is admission done")

        raw_whitespace = "   What    courses     are offered?   "
        self.assertEqual(CollegeChatbotEngine.preprocess(raw_whitespace), "what course are offered")

    def test_timing_and_schedule_matching(self):
        """Test college timing, start time, and class hours inquiries."""
        timing_queries = [
            "What is the college timing?",
            "What are the college timings?",
            "College timing",
            "College timings",
            "When does college start?",
            "What time does college start?"
        ]
        for tq in timing_queries:
            response = self.engine.get_response(tq)
            self.assertEqual(response["category"], "College", f"Query '{tq}' should match College category.")
            self.assertGreaterEqual(response["confidence"], CONFIDENCE_THRESHOLD)
            self.assertTrue(
                "8:30 AM" in response["answer"] or "working hours" in response["answer"],
                f"Query '{tq}' should return accurate timing information."
            )

    # --------------------------------------------------------------------------
    # 3. NLP Domain Query Matching Tests
    # --------------------------------------------------------------------------
    def test_course_question_matching(self):
        """Test course inquiries with exact and paraphrased queries."""
        queries = [
            "What courses are offered?",
            "Which courses are available?",
            "What programs does the college offer?",
            "Which degree programs are available?"
        ]
        for q in queries:
            response = self.engine.get_response(q)
            self.assertEqual(response["category"], "Courses", f"Query '{q}' should match Courses category.")
            self.assertGreaterEqual(response["confidence"], CONFIDENCE_THRESHOLD)
            self.assertIn("B.Tech", response["answer"])

    def test_fee_question_matching(self):
        """Test fee inquiries."""
        response = self.engine.get_response("What is the BCA fee?")
        self.assertEqual(response["category"], "Fees")
        self.assertGreaterEqual(response["confidence"], CONFIDENCE_THRESHOLD)
        self.assertIn("BCA", response["answer"])

    def test_admission_question_matching(self):
        """Test admission eligibility and process questions."""
        response = self.engine.get_response("What is the admission procedure?")
        self.assertEqual(response["category"], "Admission")
        self.assertGreaterEqual(response["confidence"], CONFIDENCE_THRESHOLD)

    def test_hostel_question_matching(self):
        """Test hostel facility inquiries."""
        response = self.engine.get_response("What are the hostel facilities?")
        self.assertEqual(response["category"], "Hostel")
        self.assertGreaterEqual(response["confidence"], CONFIDENCE_THRESHOLD)
        self.assertIn("hostel", response["answer"].lower())

    def test_placement_question_matching(self):
        """Test placement statistics queries."""
        response = self.engine.get_response("How are the college placements?")
        self.assertEqual(response["category"], "Placement")
        self.assertGreaterEqual(response["confidence"], CONFIDENCE_THRESHOLD)

    # --------------------------------------------------------------------------
    # 4. Special Intents (Greetings, Thanks, Identity, Fallback)
    # --------------------------------------------------------------------------
    def test_greeting_intent(self):
        """Test greeting queries return polite conversational response."""
        greetings = ["Hi", "Hello", "Good morning", "Hey there"]
        for g in greetings:
            response = self.engine.get_response(g)
            self.assertEqual(response["category"], "Greetings")
            self.assertEqual(response["confidence"], 1.0)
            self.assertIn("Hello", response["answer"])

    def test_thanks_intent(self):
        """Test gratitude recognition."""
        response = self.engine.get_response("Thank you so much")
        self.assertEqual(response["category"], "Gratitude")
        self.assertEqual(response["confidence"], 1.0)

    def test_bot_identity_intent(self):
        """Test identity questions."""
        response = self.engine.get_response("Who are you?")
        self.assertEqual(response["confidence"], 1.0)
        self.assertIn("College Enquiry Assistant", response["answer"])

    def test_unknown_question_fallback(self):
        """Test out-of-domain query triggers fallback message."""
        out_of_domain_query = "What is the orbital speed of satellite quantum rocket in space?"
        response = self.engine.get_response(out_of_domain_query)
        self.assertEqual(response["category"], "Unknown")
        self.assertLess(response["confidence"], CONFIDENCE_THRESHOLD)
        self.assertEqual(response["answer"], FALLBACK_MESSAGE)

    def test_empty_input(self):
        """Test empty input handling."""
        response = self.engine.get_response("   ")
        self.assertEqual(response["confidence"], 0.0)
        self.assertIn("Please type a question", response["answer"])

    # --------------------------------------------------------------------------
    # 5. Flask REST API & Public Endpoint Tests
    # --------------------------------------------------------------------------
    def test_api_health_endpoint(self):
        """GET /api/health should return running status and metadata."""
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "running")
        self.assertGreaterEqual(data["faqs_loaded"], 100)

    def test_api_chat_endpoint_valid(self):
        """POST /api/chat should return answer, category, and confidence."""
        payload = {"message": "What courses are offered?"}
        res = self.client.post(
            "/api/chat",
            data=json.dumps(payload),
            content_type="application/json"
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("answer", data)
        self.assertIn("category", data)
        self.assertIn("confidence", data)
        self.assertGreaterEqual(data["confidence"], CONFIDENCE_THRESHOLD)

    def test_api_chat_endpoint_bad_request(self):
        """POST /api/chat without message key should return HTTP 400."""
        res = self.client.post(
            "/api/chat",
            data=json.dumps({"wrong_key": "test"}),
            content_type="application/json"
        )
        self.assertEqual(res.status_code, 400)

    def test_multi_college_queries(self):
        """Test listing multiple colleges and specific institution queries."""
        # 1. List all colleges
        res_list = self.engine.get_response("List all colleges")
        self.assertEqual(res_list["category"], "Colleges")
        self.assertGreaterEqual(res_list["confidence"], CONFIDENCE_THRESHOLD)
        self.assertIn("Apex Institute", res_list["answer"])
        self.assertIn("Zenith College", res_list["answer"])
        self.assertIn("Pioneer Institute", res_list["answer"])

        # 2. Specific College query
        res_zenith = self.engine.get_response("Tell me about Zenith College of Management and Technology")
        self.assertEqual(res_zenith["category"], "Colleges")
        self.assertIn("MBA", res_zenith["answer"])

        # 3. Pharmacy College query
        res_pharmacy = self.engine.get_response("Which college offers Pharmacy or Medical courses?")
        self.assertEqual(res_pharmacy["category"], "Colleges")
        self.assertIn("Pioneer Institute", res_pharmacy["answer"])

        # 4. Law Academy query
        res_law = self.engine.get_response("Which college offers Law or LLB courses?")
        self.assertEqual(res_law["category"], "Colleges")
        self.assertIn("Apex Global Law Academy", res_law["answer"])

    def test_api_colleges_endpoint(self):
        """GET /api/colleges should return list of all 5 institutions."""
        res = self.client.get("/api/colleges")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("colleges", data)
        self.assertEqual(data["total_colleges"], 5)
        college_ids = [c["id"] for c in data["colleges"]]
        self.assertEqual(set(college_ids), {"aiet", "zcmt", "piphs", "hcacs", "agla"})

    def test_index_page(self):
        """GET / should render the HTML chat interface with login buttons."""
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"College Enquiry Assistant", res.data)
        self.assertIn(b"Student Login", res.data)
        self.assertIn(b"College Admin Login", res.data)

    # --------------------------------------------------------------------------
    # 6. Authentication & User Management Tests
    # --------------------------------------------------------------------------
    def test_login_page_renders(self):
        """GET /login should render the login form with student & admin tabs."""
        res = self.client.get("/login")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Welcome Back", res.data)
        self.assertIn(b"Student Portal", res.data)
        self.assertIn(b"College Admin", res.data)

    def test_register_page_renders(self):
        """GET /register should render the student registration form."""
        res = self.client.get("/register")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Create Student Account", res.data)

    def test_student_login_flow(self):
        """POST /login with student credentials should authenticate and redirect to student dashboard."""
        res = self.client.post("/login", data={
            "email": "student@apex.edu",
            "password": "student123",
            "role": "student"
        }, follow_redirects=True)
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Student Services Portal", res.data)
        self.assertIn(b"Aarav Sharma", res.data)

    def test_college_admin_login_flow(self):
        """POST /login with admin credentials should authenticate and redirect to college dashboard."""
        res = self.client.post("/login", data={
            "email": "admin@apex.edu",
            "password": "admin123",
            "role": "college_admin"
        }, follow_redirects=True)
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"College Administration Portal", res.data)
        self.assertIn(b"Dr. Rajesh Verma", res.data)

    def test_invalid_login_credentials(self):
        """POST /login with wrong password should fail with error message."""
        res = self.client.post("/login", data={
            "email": "student@apex.edu",
            "password": "wrongpassword999",
            "role": "student"
        }, follow_redirects=True)
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Invalid email or password", res.data)

    def test_unauthorized_dashboard_access(self):
        """Accessing dashboards without logging in should redirect to login."""
        # Create fresh unauthenticated client
        fresh_client = app.test_client()
        res_student = fresh_client.get("/student/dashboard", follow_redirects=True)
        self.assertEqual(res_student.status_code, 200)
        self.assertIn(b"Please sign in", res_student.data)

        res_admin = fresh_client.get("/college/dashboard", follow_redirects=True)
        self.assertEqual(res_admin.status_code, 200)
        self.assertIn(b"Please sign in", res_admin.data)

    def test_new_student_registration(self):
        """POST /register should register new student, establish session, and open dashboard."""
        import time
        test_email = f"student_test_{int(time.time() * 1000)}@apex.edu"
        res = self.client.post("/register", data={
            "name": "Kavita Rao",
            "email": test_email,
            "password": "password123",
            "confirm_password": "password123",
            "college_id": "zcmt",
            "student_id_or_dept": "ZCMT-MBA-042",
            "phone": "+91-9988776655"
        }, follow_redirects=True)
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Kavita Rao", res.data)
        self.assertIn(b"Student Services Portal", res.data)

    # --------------------------------------------------------------------------
    # 7. Student Inquiries & Admin Reply Workflow Tests
    # --------------------------------------------------------------------------
    def test_student_inquiry_and_admin_reply_workflow(self):
        """Test submitting student inquiry ticket and admin reply with status update."""
        client = app.test_client()
        # 1. Log in as Student
        client.post("/login", data={
            "email": "student@apex.edu",
            "password": "student123",
            "role": "student"
        })

        # 2. Submit Inquiry via API
        inq_res = client.post("/api/student/inquiries", json={
            "subject": "Inquiry about AI & Robotics Lab Schedule",
            "message": "When will the advanced robotics laboratory be open for semester 5 students?",
            "category": "Facilities"
        })
        self.assertEqual(inq_res.status_code, 201)
        inq_data = inq_res.get_json()
        self.assertTrue(inq_data["success"])
        inquiry_id = inq_data["inquiry_id"]

        # 3. Log in as Admin
        client.post("/login", data={
            "email": "admin@apex.edu",
            "password": "admin123",
            "role": "college_admin"
        })

        # 4. Admin replies to inquiry
        reply_res = client.post(f"/api/admin/inquiries/{inquiry_id}/reply", json={
            "response": "The AI & Robotics lab will be accessible from 9 AM to 6 PM on all working weekdays.",
            "status": "resolved"
        })
        self.assertEqual(reply_res.status_code, 200)
        self.assertTrue(reply_res.get_json()["success"])

    # --------------------------------------------------------------------------
    # 8. Dynamic FAQ Knowledge Base Management & Model Retraining Tests
    # --------------------------------------------------------------------------
    def test_dynamic_faq_crud_and_nlp_retrain(self):
        """Test admin adding new FAQ, verifying live NLP retrain, querying it, and deleting it."""
        client = app.test_client()
        # Log in as Admin
        client.post("/login", data={
            "email": "admin@apex.edu",
            "password": "admin123",
            "role": "college_admin"
        })

        unique_question = "What is the specialized Cyber Security Quantum Cryptography certification?"
        unique_answer = "The Cyber Security Quantum Cryptography course is a 6-month certified diploma program offered jointly with national defense research agencies."

        # 1. Add FAQ
        add_res = client.post("/api/admin/faqs", json={
            "category": "Courses",
            "question": unique_question,
            "answer": unique_answer
        })
        self.assertEqual(add_res.status_code, 201)
        faq_data = add_res.get_json()
        self.assertTrue(faq_data["success"])
        new_faq_id = faq_data["faq"]["id"]

        # 2. Query Chatbot immediately with this newly added question!
        chat_res = self.client.post("/api/chat", json={
            "message": "tell me about cyber security quantum cryptography certification"
        })
        self.assertEqual(chat_res.status_code, 200)
        chat_data = chat_res.get_json()
        self.assertIn("Quantum Cryptography", chat_data["answer"])
        self.assertGreaterEqual(chat_data["confidence"], CONFIDENCE_THRESHOLD)

        # 3. Delete FAQ
        del_res = client.delete(f"/api/admin/faqs/{new_faq_id}")
        self.assertEqual(del_res.status_code, 200)
        self.assertTrue(del_res.get_json()["success"])

    # --------------------------------------------------------------------------
    # 9. Notice Board & Announcements Tests
    # --------------------------------------------------------------------------
    def test_announcements_crud(self):
        """Test creating and deleting announcements."""
        client = app.test_client()
        client.post("/login", data={
            "email": "admin@apex.edu",
            "password": "admin123",
            "role": "college_admin"
        })

        # Create Notice
        notice_res = client.post("/api/admin/announcements", json={
            "title": "Semester Break Notice 2026",
            "content": "College will remain closed for semester break from October 1 to October 10.",
            "priority": "important"
        })
        self.assertEqual(notice_res.status_code, 201)
        notice_id = notice_res.get_json()["notice_id"]

        # Delete Notice
        del_notice_res = client.delete(f"/api/admin/announcements/{notice_id}")
        self.assertEqual(del_notice_res.status_code, 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
