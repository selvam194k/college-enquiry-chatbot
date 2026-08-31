# College Enquiry Chatbot – AI-Based College Information Assistant

[![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Flask-brightgreen.svg)](https://palletsprojects.com/p/flask/)
[![NLP Engine](https://img.shields.io/badge/NLP-TF--IDF%20%2B%20Cosine%20Similarity-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

An intelligent, lightweight, and local AI-powered chatbot designed to answer student, parent, and visitor inquiries regarding college courses, fee structures, admission processes, hostel facilities, campus timings, placements, examinations, scholarships, and departments.

Built as an undergraduate AI/ML mini-project using **Python**, **Flask**, and **Scikit-Learn (TF-IDF Vectorization and Cosine Similarity)** with a modern, responsive web interface. **Requires no paid APIs, no OpenAI keys, and runs 100% locally and offline.**

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Objectives](#2-objectives)
3. [Key Features](#3-key-features)
4. [Technology Stack](#4-technology-stack)
5. [System Architecture](#5-system-architecture)
6. [Dataset Description](#6-dataset-description)
7. [NLP Methodology & Mathematical Model](#7-nlp-methodology--mathematical-model)
8. [Project Directory Structure](#8-project-directory-structure)
9. [Installation & Setup Guide](#9-installation--setup-guide)
10. [Running the Application](#10-running-the-application)
11. [REST API Documentation](#11-rest-api-documentation)
12. [20 Example Questions for Presentation & Demo](#12-20-example-questions-for-presentation--demo)
13. [Testing & Quality Assurance](#13-testing--quality-assurance)
14. [How to Replace Sample Data with Real College Data](#14-how-to-replace-sample-data-with-real-college-data)
15. [Limitations & Challenges](#15-limitations--challenges)
16. [Future Enhancements](#16-future-enhancements)
17. [Viva Voce / Defense Questions & Answers](#17-viva-voce--defense-questions--answers)

---

## 1. Project Overview

Higher education institutions receive thousands of recurring queries each academic season regarding admissions, cutoffs, tuition fees, scholarship schemes, accommodation, and career placements. Manual helpdesks often face long wait times and high administrative burdens.

The **College Enquiry Chatbot** solves this challenge by implementing an automated **Information Retrieval (IR) and Natural Language Processing (NLP)** pipeline. The chatbot processes queries in natural human language, maps them to an institutional FAQ knowledge base using vector space similarity, and delivers instantaneous, precise answers with confidence metrics.

---

## 2. Objectives

* **Automate Helpdesk Operations**: Provide 24/7 instant answers to routine student and parent inquiries.
* **Semantic Flexibility**: Recognize multiple paraphrased variations of the same query (e.g., *"What courses are offered?"* vs. *"Which degree programs are available?"*).
* **Zero API Cost & Privacy**: Run entirely on the local machine without dependencies on paid LLM APIs or internet connectivity.
* **Extensible & Maintainable**: Separate the college data into an easy-to-edit JSON dataset so non-technical administrators can update policies, fees, or contact details.
* **Academic Suitability**: Serve as a clear, well-documented AI/ML demonstration of TF-IDF, Vector Space Models, Cosine Similarity, and RESTful web development.

---

## 3. Key Features

* 💬 **Natural Query Matching**: Maps conversational language to institutional data using TF-IDF n-grams (unigrams + bigrams).
* 🎯 **Cosine Similarity Ranking**: Computes vector angle distances between questions to extract the highest scoring answer.
* 🛡️ **Confidence Thresholding**: Prevents hallucinations by returning a polite fallback message whenever the similarity score falls below the configurable threshold (`CONFIDENCE_THRESHOLD = 0.35`).
* 👋 **Conversational Intent Handling**: Native recognition of greetings (*"Hi"*, *"Good morning"*), gratitude (*"Thank you"*), bot identity (*"Who are you?"*), and farewells.
* 🎓 **Student Self-Service Portal**: Secure student sign-in/registration, personal dashboard, inquiry submission & support ticket tracking, notice board, and integrated AI assistant.
* 🏛️ **College Administration & Staff Portal**: Official staff portal with live KPI analytics, student ticket responder, notice board publisher, student directory, and query audit logs.
* 📚 **Real-Time Knowledge Base Editor**: College Admins can add, edit, or delete FAQ entries directly from their dashboard—the AI chatbot engine automatically retrains and re-vectorizes in real-time with zero server restart!
* ⚡ **Quick Inquiry Chips**: Interactive suggestion pills for fast access to popular topics (*Courses*, *Fees*, *Admission*, *Hostel*, *Placement*, *Timings*).
* 📱 **Modern & Responsive UI**: Clean, academic slate/indigo theme with message bubbles, timestamps, typing indicator, and mobile-friendly design.
* 🧹 **Session Management**: One-click "Clear Chat" functionality to reset conversations.
* 📊 **RESTful API**: Standardized JSON endpoints for easy integration with mobile apps, web portals, or third-party platforms.

---

## 4. Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.8+ (tested on Python 3.12) | Core backend programming language |
| **Web Framework** | Flask | Lightweight WSGI web framework and REST API |
| **NLP & ML** | Scikit-Learn (`TfidfVectorizer`, `cosine_similarity`) | Text vectorization and similarity matching |
| **Numerical Processing** | NumPy | High-performance array and vector operations |
| **Frontend** | HTML5, CSS3, Modern Vanilla JavaScript | Responsive client-side chat interface |
| **Knowledge Base** | JSON (`college_faq.json`) | Lightweight, portable FAQ database |
| **Testing** | Python `unittest` | Automated unit and integration testing |

---

## 5. System Architecture

The following diagram illustrates the complete end-to-end request-response cycle:

```
+-----------------------------------------------------------------------------+
|                                USER BROWSER                                 |
|  [ User Types: "What is the BCA fee?" ] OR [ Clicks "💰 Fees" Suggestion ]  |
+-----------------------------------------------------------------------------+
                                       |
                            HTTP POST /api/chat
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                               FLASK BACKEND                                 |
|                                                                             |
|  1. Text Preprocessor:                                                      |
|     - Convert to lowercase                                                  |
|     - Expand contractions ("what's" -> "what is")                           |
|     - Strip special characters & punctuation                                |
|     - Normalize whitespace                                                  |
|                                                                             |
|  2. Rule-Based Intent Detector:                                             |
|     - Checks for Greetings, Gratitude, Bot Identity, Farewells              |
|                                                                             |
|  3. TF-IDF Vectorizer (scikit-learn):                                       |
|     - Transforms cleaned query into a vector in vocabulary space            |
|                                                                             |
|  4. Cosine Similarity Engine:                                               |
|     - Computes dot product against pre-computed FAQ vectors                 |
|     - Extracts highest similarity score (S_max) and FAQ index               |
|                                                                             |
|  5. Confidence Threshold Evaluator:                                         |
|     - IF S_max >= 0.30: Return Matched Answer & Category                    |
|     - ELSE: Return Polite Fallback Helpdesk Message                         |
+-----------------------------------------------------------------------------+
                                       |
                             JSON HTTP Response
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                          CLIENT-SIDE INTERFACE                              |
|  - Appends bot message bubble with category tag & confidence score badge    |
|  - Auto-scrolls smoothly to bottom of chat area                             |
+-----------------------------------------------------------------------------+
```

---

## 6. Dataset Description

The knowledge base is stored in [`data/college_faq.json`](data/college_faq.json) containing over 125 categorized FAQ records.

### Dataset Schema:
```json
{
  "id": 31,
  "category": "Fees",
  "question": "What is the BCA fee?",
  "answer": "The annual tuition fee for BCA is approximately Rs. 55,000 to Rs. 65,000 per academic year, payable in two semester installments."
}
```

### Supported Categories:
1. **College**: History, accreditation (NAAC 'A+', NBA, AICTE), timings, working hours, NIRF rankings.
2. **Admission**: Eligibility criteria, application process, accepted entrance tests (JEE, CET, CAT, GATE), documents required, lateral entry.
3. **Courses**: Undergraduate (B.Tech, BCA, BBA, B.Com), Postgraduate (M.Tech, MCA, MBA), Ph.D., specializations in AI, Data Science, and Cyber Security.
4. **Fees**: Branch-wise fee structure, payment methods, installments, exam fees, refund policy.
5. **Departments**: Computer Science, ECE, Mechanical, Civil, Management Studies, Science & Humanities.
6. **Faculty**: Teacher qualifications (Ph.D. holders), student-to-faculty ratio (15:1), research mentoring.
7. **Library**: Timings, book lending limits, digital e-library, IEEE/Springer journal access, fines.
8. **Hostel**: Accommodation types (AC/Non-AC), mess menus, Wi-Fi, curfew rules, security.
9. **Transport**: Bus routes, fleet size (35+ buses), annual charges, nearest metro station, parking.
10. **Placement**: Placement percentage (92%), highest package (44 LPA), average package (6.5 LPA), top recruiters (Amazon, TCS, Infosys, Microsoft), internship assistance.
11. **Examination**: CGPA grading scale, internal assessment weightage (40%), pass criteria, revaluation, backlog rules.
12. **Scholarships**: Merit fee waivers (up to 100%), sports quota concessions, national scholarship portal (NSP) assistance.
13. **Facilities**: Campus Wi-Fi (1 Gbps), cafeteria, 24/7 health center & ambulance, sports complex, ATM, auditorium.
14. **Clubs**: Technical clubs (Coding Club, Robotics, Hackathons), cultural fests (*Euphoria*), NCC/NSS units.
15. **Contact**: Principal and Dean emails, admissions helpline number, physical campus address, official portal.

---

## 7. NLP Methodology & Mathematical Model

### 1. Text Preprocessing
Raw natural language text contains noise, irregular casing, and punctuation that reduce keyword matching efficiency. The preprocessing pipeline performs:
$$\text{Raw Text} \xrightarrow{\text{Lowercase}} \text{Contraction Expansion} \xrightarrow{\text{Punctuation Stripping}} \text{Whitespace Normalization}$$

### 2. Term Frequency - Inverse Document Frequency (TF-IDF)
TF-IDF converts text documents into numerical feature vectors that reflect how important a word is to a document within the entire corpus.

* **Term Frequency ($\text{TF}$)**: Measures frequency of term $t$ in question $d$:
  $$\text{TF}(t, d) = \frac{f_{t,d}}{\sum_{t' \in d} f_{t',d}}$$
  *(With sublinear scaling: $1 + \log(\text{TF})$ if $\text{TF} > 0$)*

* **Inverse Document Frequency ($\text{IDF}$)**: Measures how rare or common a word is across all $N$ questions:
  $$\text{IDF}(t, D) = \log\left(\frac{1 + N}{1 + |\{d \in D : t \in d\}|}\right) + 1$$

* **TF-IDF Weight**:
  $$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D)$$

Using $n$-grams of range $(1, 2)$, the vectorizer captures both individual words (*"hostel"*, *"bca"*) and two-word phrases (*"fee structure"*, *"admission procedure"*).

### 3. Cosine Similarity Matching
The degree of similarity between the vectorized user query $\vec{q}$ and a dataset question $\vec{d_i}$ is calculated as the cosine of the angle between their respective vectors in multi-dimensional space:

$$\text{Cosine Similarity}(\vec{q}, \vec{d_i}) = \cos(\theta) = \frac{\vec{q} \cdot \vec{d_i}}{\|\vec{q}\|_2 \cdot \|\vec{d_i}\|_2} = \frac{\sum_{k=1}^{V} q_k \cdot d_{ik}}{\sqrt{\sum_{k=1}^{V} q_k^2} \cdot \sqrt{\sum_{k=1}^{V} d_{ik}^2}}$$

* **Range**: Values range from $0.0$ (completely orthogonal / no common terms) to $1.0$ (identical vector direction).
* The algorithm selects the index $i^* = \arg\max_i \text{Cosine Similarity}(\vec{q}, \vec{d_i})$.

### 4. Threshold Fallback
$$\text{Response} = \begin{cases} \text{Answer}(i^*) & \text{if } \max_i \text{Similarity}(\vec{q}, \vec{d_i}) \ge \tau \\ \text{Fallback Helpdesk Message} & \text{otherwise} \end{cases}$$
*(Default $\tau = 0.30$)*

---

## 8. Project Directory Structure

```
college-enquiry-chatbot/
│
├── app.py                     # Flask server, REST API & NLP ChatbotEngine
├── requirements.txt           # Python package dependencies
├── test_chatbot.py            # Automated test suite (unit + integration)
├── README.md                  # Complete project documentation
│
├── data/
│   └── college_faq.json       # 125+ categorized college FAQ records
│
├── templates/
│   └── index.html             # Chatbot web interface HTML5 template
│
├── static/
│   ├── style.css              # Responsive academic styling & animations
│   └── script.js              # Client-side chat logic & API communication
│
└── screenshots/
    └── README.txt             # Guidelines for capturing viva presentation screenshots
```

---

## 9. Installation & Setup Guide

### Prerequisites
* **Python 3.8 or higher** installed on your system.
* Check your Python version:
  ```bash
  python --version
  ```

### Step 1: Clone or Navigate to Project Directory
```bash
cd college-enquiry-chatbot
```

### Step 2: Create a Python Virtual Environment (Recommended)
* **On Windows**:
  ```bash
  python -m venv venv
  venv\Scripts\activate
  ```
* **On macOS / Linux**:
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 10. Running the Application

### Start the Flask Server
```bash
python app.py
```

### Access the Web Application
Open your web browser and navigate to:
```
http://127.0.0.1:5000
```
or
```
http://localhost:5000
```

You can now interact with the chatbot, test sample inquiries, and click suggestion chips!

### Demo Login Accounts for Testing & Viva Voce

The application comes pre-seeded with ready-to-use demo accounts for presentation:

| Role | Email | Password | Pre-configured Details |
| :--- | :--- | :--- | :--- |
| **🎓 Student Demo** | `student@apex.edu` | `student123` | Aarav Sharma (AIET, APEX2026-CS104) |
| **🏛️ College Admin Demo** | `admin@apex.edu` | `admin123` | Dr. Rajesh Verma (Academic Administration) |

> 💡 *Tip*: The Sign-In page (`/login`) includes **1-click quick-fill buttons** to instantly autofill demo credentials!

---

## 11. REST API Documentation

The backend exposes clean RESTful API endpoints for seamless integration:

### 1. Send Chat Message
* **Endpoint**: `POST /api/chat`
* **Headers**: `Content-Type: application/json`
* **Request Body**:
  ```json
  {
    "message": "What is the BCA fee?"
  }
  ```
* **Success Response (HTTP 200)**:
  ```json
  {
    "answer": "The annual tuition fee for BCA is approximately Rs. 55,000 to Rs. 65,000 per academic year, payable in two semester installments.",
    "category": "Fees",
    "confidence": 0.82,
    "matched_question": "What is the BCA fee?"
  }
  ```
* **Error Response (HTTP 400)**:
  ```json
  {
    "error": "Bad Request. JSON payload must contain a 'message' key."
  }
  ```

* **cURL Example**:
  ```bash
  curl -X POST http://127.0.0.1:5000/api/chat \
    -H "Content-Type: application/json" \
    -d "{\"message\": \"What courses are offered?\"}"
  ```

---

### 2. Health Check & Model Metadata
* **Endpoint**: `GET /api/health`
* **Success Response (HTTP 200)**:
  ```json
  {
    "status": "running",
    "faqs_loaded": 125,
    "model": "TF-IDF + Cosine Similarity",
    "confidence_threshold": 0.30
  }
  ```

---

### 3. Retrieve FAQ Categories
* **Endpoint**: `GET /api/categories`
* **Success Response (HTTP 200)**:
  ```json
  {
    "categories": [
      "Admission",
      "Clubs",
      "College",
      "Colleges",
      "Contact",
      "Courses",
      "Departments",
      "Examination",
      "Facilities",
      "Faculty",
      "Fees",
      "General",
      "Hostel",
      "Library",
      "Placement",
      "Scholarships",
      "Transport"
    ],
    "total_categories": 17
  }
  ```

---

### 4. Retrieve Multi-College Directory
* **Endpoint**: `GET /api/colleges`
* **Success Response (HTTP 200)**:
  ```json
  {
    "colleges": [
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
        "degrees": ["MBA", "MCA", "BBA", "BCA"],
        "fees_range": "Rs. 50,000 - Rs. 1,20,000 / year"
      },
      {
        "id": "piphs",
        "name": "Pioneer Institute of Pharmacy & Health Sciences",
        "short_name": "Pioneer Pharmacy (PIPHS)",
        "icon": "💊",
        "category": "Pharmacy & Healthcare",
        "degrees": ["B.Pharm", "D.Pharm", "M.Pharm", "B.Sc Nursing"],
        "fees_range": "Rs. 50,000 - Rs. 1,10,000 / year"
      },
      {
        "id": "hcacs",
        "name": "Horizon College of Arts, Commerce & Science",
        "short_name": "Horizon Arts & Science (HCACS)",
        "icon": "📚",
        "category": "Arts, Commerce & Sciences",
        "degrees": ["B.Com (Hons)", "B.Sc Data Science", "BA Journalism", "M.Sc"],
        "fees_range": "Rs. 35,000 - Rs. 60,000 / year"
      },
      {
        "id": "agla",
        "name": "Apex Global Law Academy",
        "short_name": "Apex Law Academy (AGLA)",
        "icon": "⚖️",
        "category": "Legal Studies",
        "degrees": ["5-Year BA LL.B", "5-Year BBA LL.B", "3-Year LL.B", "LL.M"],
        "fees_range": "Rs. 60,000 - Rs. 80,000 / year"
      }
    ],
    "total_colleges": 5
  }
  ```

---

## 12. 20 Example Questions for Presentation & Demo

Use these 20 curated questions during your **project demonstration and viva presentation** to show the chatbot's versatility across different categories:

| # | Question to Ask | Target Category | Expected Key Information in Answer |
|---|---|---|---|
| 1 | `Hello, good morning!` | **Greetings** | Friendly welcome greeting & prompt |
| 2 | `What courses are offered?` | **Courses** | B.Tech, BCA, BBA, M.Tech, MCA, MBA programs |
| 3 | `What B.Tech specializations are available?` | **Courses** | CSE, AI & DS, Cyber Security, ECE, Mechanical, Civil |
| 4 | `What is the admission procedure?` | **Admission** | Entrance exams (JEE/CET), online portal application |
| 5 | `What are the eligibility criteria for B.Tech?` | **Admission** | 10+2 with Physics, Maths & Chemistry (min 50%) |
| 6 | `What is the BCA fee?` | **Fees** | Rs. 55,000 to Rs. 65,000 per year |
| 7 | `What is the fee structure for B.Tech?` | **Fees** | Rs. 85,000 to Rs. 1,10,000 per year |
| 8 | `Can I pay fees in installments?` | **Fees** | Two equal semester installments |
| 9 | `What are the college timings?` | **College** | 8:30 AM to 4:30 PM (Mon-Fri) |
| 10 | `Is the college accredited?` | **College** | AICTE approved, NBA, NAAC 'A+' Grade |
| 11 | `What are the library timings?` | **Library** | 8:00 AM to 8:00 PM (Reading hall open till 10 PM) |
| 12 | `What are the hostel facilities?` | **Hostel** | Separate boys/girls hostel, Wi-Fi, mess, gym, 24/7 security |
| 13 | `What is the hostel fee?` | **Hostel** | Rs. 65,000 to Rs. 85,000 per year including food |
| 14 | `Does the college provide bus transport?` | **Transport** | Fleet of 35+ buses covering city routes |
| 15 | `How are the college placements?` | **Placement** | 92% placement rate, 150+ recruiters |
| 16 | `What was the highest package offered?` | **Placement** | Rs. 44 LPA international, Rs. 28 LPA domestic |
| 17 | `What scholarships are available?` | **Scholarships** | Merit scholarships (up to 100%), sports quota, NSP |
| 18 | `Tell me about student clubs and fests.` | **Clubs** | Coding Club, Robotics, Hackathons, 'Euphoria' fest |
| 19 | `What is the contact information of the college?` | **Contact** | Phone numbers, email, physical address, portal |
| 20 | `What is the distance between Earth and Mars?` | **Unknown (Fallback)** | Fallback message: *"I don't have information about that. Please contact admissions office."* |

---

## 13. Testing & Quality Assurance

An automated test suite is provided in `test_chatbot.py` to verify:
* FAQ dataset formatting, record counts, and category coverage.
* Text normalization and contraction expansion.
* Cosine similarity matching accuracy for courses, fees, admissions, hostels, and placements.
* Intent recognition (greetings, thanks, bot identity).
* Fallback mechanism on out-of-domain queries.
* REST API health check, chat endpoint, and bad request error codes.

### Running the Test Suite
```bash
python -m unittest test_chatbot.py -v
```

### Expected Test Result
```
test_admission_question_matching (test_chatbot.TestCollegeChatbot.test_admission_question_matching) ... ok
test_api_chat_endpoint_bad_request (test_chatbot.TestCollegeChatbot.test_api_chat_endpoint_bad_request) ... ok
test_api_chat_endpoint_valid (test_chatbot.TestCollegeChatbot.test_api_chat_endpoint_valid) ... ok
test_api_health_endpoint (test_chatbot.TestCollegeChatbot.test_api_health_endpoint) ... ok
test_bot_identity_intent (test_chatbot.TestCollegeChatbot.test_bot_identity_intent) ... ok
test_course_question_matching (test_chatbot.TestCollegeChatbot.test_course_question_matching) ... ok
test_dataset_size_and_structure (test_chatbot.TestCollegeChatbot.test_dataset_size_and_structure) ... ok
test_empty_input (test_chatbot.TestCollegeChatbot.test_empty_input) ... ok
test_fee_question_matching (test_chatbot.TestCollegeChatbot.test_fee_question_matching) ... ok
test_greeting_intent (test_chatbot.TestCollegeChatbot.test_greeting_intent) ... ok
test_hostel_question_matching (test_chatbot.TestCollegeChatbot.test_hostel_question_matching) ... ok
test_index_page (test_chatbot.TestCollegeChatbot.test_index_page) ... ok
test_placement_question_matching (test_chatbot.TestCollegeChatbot.test_placement_question_matching) ... ok
test_preprocessing (test_chatbot.TestCollegeChatbot.test_preprocessing) ... ok
test_thanks_intent (test_chatbot.TestCollegeChatbot.test_thanks_intent) ... ok
test_unknown_question_fallback (test_chatbot.TestCollegeChatbot.test_unknown_question_fallback) ... ok

----------------------------------------------------------------------
Ran 16 tests in 0.450s

OK
```

---

## 14. How to Replace Sample Data with Real College Data

All institutional data is cleanly separated in [`data/college_faq.json`](data/college_faq.json). To customize the chatbot for your specific college or university:

1. Open `data/college_faq.json` in any text editor.
2. Edit the `"answer"` values with your college's actual fee structure, course names, cutoff marks, contact numbers, and address.
3. To add new questions, append a new JSON object:
   ```json
   {
     "id": 126,
     "category": "Admission",
     "question": "What is the cutoff rank for Computer Science?",
     "answer": "The expected cutoff rank for CSE under State CET counseling is within top 2,500 ranks."
   }
   ```
4. Save the file and restart the Flask server (`python app.py`). The NLP engine automatically vectorizes the updated dataset on startup!

---

## 15. Limitations & Challenges

1. **Keyword Overlap Dependency**: As a statistical vector-space retrieval model, TF-IDF relies on shared $n$-grams. If a user query uses extreme synonyms not present in the FAQ training vocabulary, similarity scores may be lower.
2. **Static Knowledge Base**: Does not query live databases dynamically (e.g., real-time seat availability or individual student grade lookups).
3. **Single-turn Q&A**: Each query is evaluated independently without maintaining deep multi-turn conversational context (e.g., resolving *"How much does it cost?"* following *"Tell me about BCA"*).

---

## 16. Future Enhancements

* 🧠 **Transformer Embeddings (BERT / Sentence-Transformers)**: Incorporate lightweight transformer embeddings (e.g., `all-MiniLM-L6-v2`) for deeper semantic understanding.
* 🎙️ **Voice Integration (Speech-to-Text & Text-to-Speech)**: Add Web Speech API integration to allow students to speak their questions and hear answers.
* 🌐 **Multilingual Support**: Enable query and answer translation into regional languages.
* 🗄️ **Admin Dashboard**: Web interface for college administrators to add, edit, or delete FAQ records with an audit trail.
* 📈 **Analytics & Feedback**: Track common unanswered queries to continuously improve the FAQ dataset.

---

## 17. Viva Voce / Defense Questions & Answers

### Q1: Why did you choose TF-IDF and Cosine Similarity instead of an LLM or Deep Learning?
> **Answer**: TF-IDF and Cosine Similarity provide a deterministic, lightweight, and explainable Information Retrieval solution. It runs locally without expensive GPU hardware, requires no paid API keys, has sub-millisecond response latency, and guarantees that answers strictly come from verified institutional records without hallucinations.

### Q2: What is the purpose of the confidence threshold?
> **Answer**: The confidence threshold ($\tau = 0.30$) acts as a safety boundary. If the similarity between the user query and the best matching FAQ is below $\tau$, the bot gracefully responds with a fallback message rather than presenting an incorrect answer.

### Q3: How are unigrams and bigrams utilized in this project?
> **Answer**: By configuring `ngram_range=(1, 2)`, the TF-IDF vectorizer captures single words like *"hostel"* as well as two-word compound phrases like *"fee structure"* and *"admission criteria"*, significantly improving retrieval accuracy for multi-word academic concepts.

### Q4: How is sublinear TF scaling beneficial?
> **Answer**: Sublinear term frequency ($1 + \log(\text{TF})$) prevents frequently repeated words in long questions from disproportionately dominating the similarity score over rare, highly informative keywords.

---

## 📄 License
This project is open-source under the [MIT License](LICENSE).
