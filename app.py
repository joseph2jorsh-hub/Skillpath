import streamlit as st
import pandas as pd
import json
import os
import hashlib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import numpy as np
from datetime import datetime

# ===================== PAGE CONFIG =====================
st.set_page_config(
    page_title="Career Guidance AI - Professional Edition",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional CSS Styling - Modern & Vibrant
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Playfair+Display:wght@700;800&family=Space+Grotesk:wght@600;700&display=swap');
    
    * { 
        font-family: 'Inter', sans-serif;
        margin: 0;
        padding: 0;
    }
    
    body { 
        background: linear-gradient(135deg, #0f0f1e 0%, #16213e 100%);
        color: #fff;
    }
    
    h1, h2, h3, h4 { 
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
    }
    }
    
    /* Main Banner */
    .main-banner {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 25%, #f093fb 50%, #4facfe 75%, #00f2fe 100%);
        background-size: 400% 400%;
        animation: gradient 15s ease infinite;
        color: white;
        padding: 100px 40px;
        text-align: center;
        border-radius: 20px;
        margin-bottom: 50px;
        box-shadow: 0 20px 60px rgba(102, 126, 234, 0.5);
        position: relative;
        overflow: hidden;
    }
    
    .main-banner::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.1) 1px, transparent 1px);
        background-size: 50px 50px;
        animation: float 20s linear infinite;
    }
    
    @keyframes gradient {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    @keyframes float {
        0% { transform: translate(0, 0); }
        100% { transform: translate(50px, 50px); }
    }
    
    .main-banner h1 { 
        font-size: 4em;
        margin: 0; 
        text-shadow: 0 4px 20px rgba(0,0,0,0.3);
        font-weight: 800;
        position: relative;
        z-index: 1;
        letter-spacing: -2px;
    }
    
    .main-banner p { 
        font-size: 1.4em;
        margin-top: 15px;
        opacity: 0.95;
        font-weight: 400;
        position: relative;
        z-index: 1;
        letter-spacing: 0.5px;
    }
    
    /* Cards */
    .path-card {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        padding: 50px;
        border-radius: 20px;
        text-align: center;
        cursor: pointer;
        transition: all 0.4s cubic-bezier(0.34, 1.56, 0.64, 1);
        box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37);
        color: white;
    }
    
    .path-card:hover {
        transform: translateY(-20px) scale(1.05);
        background: rgba(102, 126, 234, 0.2);
        box-shadow: 0 20px 50px rgba(102, 126, 234, 0.6);
        border: 1px solid rgba(102, 126, 234, 0.5);
    }
    
    .path-card div:first-child {
        font-size: 5em;
        animation: bounce 2s infinite;
    }
    
    @keyframes bounce {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-20px); }
    }
    
    .path-card h2 { 
        font-size: 2.5em;
        margin-top: 20px;
        background: linear-gradient(135deg, #667eea, #764ba2, #f093fb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    /* Career Card */
    .career-card {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(240, 147, 251, 0.1) 100%);
        border: 2px solid;
        border-image: linear-gradient(135deg, #667eea, #764ba2, #f093fb) 1;
        padding: 30px;
        border-radius: 15px;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.2), inset 0 0 20px rgba(255, 255, 255, 0.05);
        margin-bottom: 25px;
        transition: all 0.3s ease;
        color: white;
    }
    
    .career-card:hover {
        box-shadow: 0 15px 50px rgba(102, 126, 234, 0.4), inset 0 0 30px rgba(102, 126, 234, 0.1);
        transform: translateY(-5px);
    }
    
    .career-card h3 { 
        background: linear-gradient(135deg, #667eea, #f093fb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2em;
        margin-top: 0;
    }
    
    /* Roadmap */
    .roadmap-container {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.05) 0%, rgba(240, 147, 251, 0.05) 100%);
        padding: 50px;
        border-radius: 20px;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.15);
        margin: 30px 0;
        border: 1px solid rgba(102, 126, 234, 0.2);
    }
    
    .roadmap-step {
        display: flex;
        align-items: center;
        margin: 40px 0;
        padding: 25px;
        background: linear-gradient(90deg, rgba(102, 126, 234, 0.1) 0%, rgba(240, 147, 251, 0.1) 100%);
        border-radius: 15px;
        border-left: 5px solid;
        border-image: linear-gradient(180deg, #667eea, #f093fb) 1;
        position: relative;
        transition: all 0.3s ease;
    }
    
    .roadmap-step:hover {
        background: linear-gradient(90deg, rgba(102, 126, 234, 0.2) 0%, rgba(240, 147, 251, 0.2) 100%);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);
    }
    
    .step-number {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        color: white;
        width: 80px;
        height: 80px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 2em;
        margin-right: 30px;
        flex-shrink: 0;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.5);
    }
    
    .step-content h4 { 
        background: linear-gradient(135deg, #667eea, #f093fb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0 0 10px 0;
        font-size: 1.4em;
    }
    
    .step-content p { 
        margin: 0;
        color: #ccc;
        font-weight: 500;
    }
    
    /* Profile Box */
    .profile-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        color: white;
        padding: 35px;
        border-radius: 15px;
        margin: 20px 0;
        box-shadow: 0 15px 40px rgba(102, 126, 234, 0.4);
    }
    
    .profile-box h3 { 
        margin-top: 0;
        color: white;
        font-size: 1.8em;
    }
    
    /* Progress Bar */
    .progress-container {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 50px;
        height: 40px;
        margin: 20px 0;
        overflow: hidden;
        box-shadow: inset 0 2px 10px rgba(0, 0, 0, 0.3);
    }
    
    .progress-bar {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        background-size: 200% 100%;
        animation: shimmer 2s infinite;
        height: 100%;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: 700;
        font-size: 1em;
        transition: width 0.5s ease;
        border-radius: 50px;
    }
    
    @keyframes shimmer {
        0%, 100% { background-position: 200% 0; }
        50% { background-position: -200% 0; }
    }
    
    /* Course Grid */
    .course-card {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.15) 0%, rgba(240, 147, 251, 0.15) 100%);
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 5px 25px rgba(0, 0, 0, 0.2);
        border: 1px solid rgba(102, 126, 234, 0.3);
        transition: all 0.3s ease;
        margin-bottom: 20px;
        color: white;
        backdrop-filter: blur(10px);
    }
    
    .course-card:hover {
        transform: translateY(-10px) rotateY(2deg);
        box-shadow: 0 15px 40px rgba(102, 126, 234, 0.4);
        border: 1px solid rgba(240, 147, 251, 0.6);
    }
    
    .course-card h4 { 
        background: linear-gradient(135deg, #667eea, #f093fb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 10px 0;
        font-size: 1.3em;
    }
    
    .course-card p {
        color: #ddd;
        font-weight: 500;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%) !important;
        color: white !important;
        border: none !important;
        font-weight: 700 !important;
        border-radius: 12px !important;
        padding: 14px 40px !important;
        font-size: 1.05em !important;
        text-transform: uppercase;
        letter-spacing: 1px;
        transition: all 0.3s cubic-bezier(0.34, 1.56, 0.64, 1) !important;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-5px) scale(1.05);
        box-shadow: 0 15px 50px rgba(102, 126, 234, 0.6) !important;
    }
    
    .stButton > button:active {
        transform: translateY(-2px);
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 15px;
        background-color: transparent;
        padding: 15px;
        border-radius: 15px;
        box-shadow: none;
    }
    
    .stTabs [data-baseweb="tab"] {
        padding: 14px 30px;
        border-radius: 12px;
        font-weight: 700;
        color: #999;
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(102, 126, 234, 0.2);
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        color: white;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4);
    }
    
    /* Input Fields */
    .stTextInput input, .stTextArea textarea, .stSelectbox select {
        background: rgba(255, 255, 255, 0.08) !important;
        border: 2px solid rgba(102, 126, 234, 0.3) !important;
        border-radius: 12px !important;
        color: white !important;
        font-weight: 500 !important;
        padding: 12px 15px !important;
        transition: all 0.3s ease !important;
    }
    
    .stTextInput input:focus, .stTextArea textarea:focus, .stSelectbox select:focus {
        border-color: #667eea !important;
        box-shadow: 0 0 20px rgba(102, 126, 234, 0.5) !important;
        background: rgba(102, 126, 234, 0.1) !important;
    }
    
    .stTextInput input::placeholder, .stTextArea textarea::placeholder {
        color: rgba(255, 255, 255, 0.5) !important;
    }
    
    /* Radio Button */
    .stRadio > label {
        color: white !important;
        font-weight: 600 !important;
    }
    
    /* Dividers */
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, #667eea, #764ba2, #f093fb, transparent);
        margin: 30px 0;
    }
    
    ::-webkit-scrollbar {
        width: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(255, 255, 255, 0.05);
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #667eea, #764ba2);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(180deg, #764ba2, #f093fb);
    }
    
    </style>
""", unsafe_allow_html=True)

# ===================== DATA MANAGEMENT =====================
DATA_DIR = "ai_data"
os.makedirs(DATA_DIR, exist_ok=True)

def load_users_db():
    """Load user database"""
    users_file = f"{DATA_DIR}/users.json"
    if os.path.exists(users_file):
        with open(users_file, 'r') as f:
            return json.load(f)
    return {}

def save_users_db(users):
    """Save user database"""
    with open(f"{DATA_DIR}/users.json", 'w') as f:
        json.dump(users, f, indent=2)

def hash_password(password):
    """Hash password"""
    return hashlib.sha256(password.encode()).hexdigest()

# ===================== AI MODELS =====================
@st.cache_resource
def load_career_data():
    """Load career dataset"""
    return pd.read_csv("career_data.csv")

@st.cache_resource
def build_ml_model(data):
    """Build ML model"""
    data["features"] = data["skills"] + " " + data["interest"]
    X = data["features"]
    y = data["career"]
    
    model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=100, stop_words='english')),
        ("clf", MultinomialNB())
    ])
    model.fit(X, y)
    return model

# Load models
career_data = load_career_data()
ml_model = build_ml_model(career_data)

# Course data for school path
SCHOOL_COURSES = {
    "Science": [
        {"name": "Physics", "desc": "Learn physics fundamentals", "next": "Engineering/Research"},
        {"name": "Chemistry", "desc": "Explore chemistry concepts", "next": "Pharmacy/Environmental Science"},
        {"name": "Biology", "desc": "Study life sciences", "next": "Medicine/Biotechnology"}
    ],
    "Arts": [
        {"name": "Literature", "desc": "Master language and literature", "next": "Journalism/Publishing"},
        {"name": "History", "desc": "Explore historical events", "next": "Archaeology/Research"},
        {"name": "Geography", "desc": "Study earth and places", "next": "Urban Planning/Geology"}
    ],
    "Commerce": [
        {"name": "Accounting", "desc": "Learn financial management", "next": "Finance/Accounting"},
        {"name": "Business Studies", "desc": "Understand business basics", "next": "Entrepreneurship/Management"},
        {"name": "Economics", "desc": "Study economic principles", "next": "Economics/Policy"}
    ],
    "Coding": [
        {"name": "Web Development", "desc": "Build websites and apps", "next": "Software Development"},
        {"name": "Data Science", "desc": "Analyze big data", "next": "Data Science/AI"},
        {"name": "Game Development", "desc": "Create interactive games", "next": "Game Development/VR"}
    ]
}

# College fields
COLLEGE_FIELDS = {
    "Engineering": {
        "specializations": ["Software Engineer", "Data Scientist", "Civil Engineer", "Mechanical Engineer"],
        "description": "Build solutions through applied science and mathematics"
    },
    "Medicine": {
        "specializations": ["MBBS", "Dentistry", "Nursing", "Mental Health Counselor"],
        "description": "Care for human health and wellness"
    },
    "Law": {
        "specializations": ["Corporate Lawyer", "Criminal Lawyer", "Constitutional Judge", "Legal Consultant"],
        "description": "Uphold justice and legal systems"
    },
    "Business": {
        "specializations": ["MBA Graduate", "Marketing Manager", "Finance Expert", "Entrepreneur"],
        "description": "Lead organizations and drive growth"
    }
}

# ===================== UI FUNCTIONS =====================
def show_header():
    """Display main header"""
    st.markdown("""
        <div class="main-banner">
            <h1>🎓 Career Guidance AI</h1>
            <p>Professional Edition | Offline-Enabled | AI-Powered</p>
        </div>
    """, unsafe_allow_html=True)

def show_roadmap(career, steps):
    """Display visual roadmap"""
    st.markdown("""
        <div class="roadmap-container">
    """, unsafe_allow_html=True)
    
    st.markdown(f"### 📍 Roadmap for {career}")
    
    for idx, step in enumerate(steps, 1):
        progress_pct = (idx / len(steps)) * 100
        st.markdown(f"""
            <div class="roadmap-step">
                <div class="step-number">{idx}</div>
                <div class="step-content">
                    <h4>{step.split('→')[0].strip()}</h4>
                    <p>Progress: {progress_pct:.0f}%</p>
                    <div class="progress-container">
                        <div class="progress-bar" style="width: {progress_pct}%;"></div>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)

# ===================== AUTHENTICATION =====================
def auth_page():
    """Authentication page"""
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("""
            <div class="profile-box">
                <h3>🔐 Welcome Back</h3>
                <p>Sign in to access your career guidance dashboard</p>
            </div>
        """, unsafe_allow_html=True)
        
        auth_mode = st.radio("Choose:", ["Login", "Create Account"], horizontal=True, label_visibility="collapsed")
        
        if auth_mode == "Create Account":
            st.markdown("### 📝 Create Your Account")
            
            col1, col2 = st.columns(2)
            with col1:
                name = st.text_input("Full Name")
            with col2:
                email = st.text_input("Email Address")
            
            password = st.text_input("Password", type="password")
            password_confirm = st.text_input("Confirm Password", type="password")
            
            if st.button("✨ Create Account", use_container_width=True):
                if not name or not email or not password:
                    st.error("❌ All fields are required!")
                elif password != password_confirm:
                    st.error("❌ Passwords don't match!")
                elif len(password) < 6:
                    st.error("❌ Password must be at least 6 characters!")
                else:
                    users = load_users_db()
                    if email in users:
                        st.error("❌ Email already registered!")
                    else:
                        users[email] = {
                            "name": name,
                            "password": hash_password(password),
                            "path": None,
                            "created": datetime.now().strftime("%Y-%m-%d"),
                            "assessments": []
                        }
                        save_users_db(users)
                        st.success("✅ Account created! Please login.")
                        st.rerun()
        
        else:  # Login
            st.markdown("### 🔓 Login to Account")
            
            email = st.text_input("Email Address")
            password = st.text_input("Password", type="password")
            
            if st.button("🚀 Login", use_container_width=True):
                users = load_users_db()
                
                if email in users and users[email]["password"] == hash_password(password):
                    st.session_state.logged_in = True
                    st.session_state.user_email = email
                    st.session_state.user_name = users[email]["name"]
                    st.session_state.user_path = users[email].get("path")
                    st.success("✅ Login successful!")
                    st.rerun()
                else:
                    st.error("❌ Invalid email or password!")

# ===================== SCHOOL PATH =====================
def school_path():
    """School student path"""
    st.markdown("## 🎒 School Student Path")
    st.write("Choose your area of interest to discover relevant courses and future career paths.")
    
    st.divider()
    
    col1, col2 = st.columns(2)
    
    with col1:
        selected_interest = st.selectbox(
            "Choose your interest area:",
            list(SCHOOL_COURSES.keys()),
            label_visibility="collapsed"
        )
    
    if selected_interest:
        courses = SCHOOL_COURSES[selected_interest]
        
        st.markdown(f"### {selected_interest} Courses")
        st.write(f"Explore these courses and build a strong foundation:")
        
        st.divider()
        
        cols = st.columns(len(courses))
        for col, course in zip(cols, courses):
            with col:
                st.markdown(f"""
                    <div class="course-card">
                        <h4>📚 {course['name']}</h4>
                        <p>{course['desc']}</p>
                        <p><strong>Next Step:</strong> {course['next']}</p>
                    </div>
                """, unsafe_allow_html=True)
        
        st.divider()
        
        # Show roadmap for this path
        roadmap_steps = [
            f"Master {selected_interest} → Develop core concepts",
            f"Choose specialization → Take specialized courses",
            f"Practice and experiments → Apply knowledge",
            f"Prepare for higher education → Boards/Entrance exams",
            f"Enter college → Continue specialization"
        ]
        
        show_roadmap(f"School to College via {selected_interest}", roadmap_steps)

# ===================== COLLEGE PATH =====================
def college_path():
    """College student path"""
    st.markdown("## 🎓 College Student Path")
    st.write("Select your field of study and let AI recommend your ideal career.")
    
    st.divider()
    
    col1, col2 = st.columns(2)
    
    with col1:
        selected_field = st.selectbox(
            "Choose your field:",
            list(COLLEGE_FIELDS.keys()),
            label_visibility="collapsed"
        )
    
    with col2:
        skills = st.text_input(
            "Your current skills:",
            placeholder="e.g., Python, Communication, Problem-solving"
        )
    
    interests = st.text_area(
        "Your interests:",
        placeholder="e.g., Technology, Problem-solving, Innovation",
        height=80
    )
    
    if st.button("🤖 Get AI Career Recommendation", use_container_width=True):
        if not skills or not interests:
            st.error("❌ Please enter both skills and interests!")
        else:
            # Get recommendation
            user_input = skills + " " + interests
            X_transformed = ml_model.named_steps['tfidf'].transform([user_input])
            probabilities = ml_model.named_steps['clf'].predict_proba(X_transformed)[0]
            
            predictions = pd.DataFrame({
                "Career": ml_model.named_steps['clf'].classes_,
                "Match Score": probabilities * 100
            }).sort_values("Match Score", ascending=False)
            
            primary = predictions.iloc[0]
            
            # Display result
            st.divider()
            
            st.markdown(f"""
                <div class="career-card">
                    <h3>🎯 Your AI-Recommended Career</h3>
                    <h2 style="color: #667eea; font-size: 2.5em; margin: 20px 0;">{primary['Career']}</h2>
                    <p><strong>AI Confidence Score:</strong> {primary['Match Score']:.1f}%</p>
                </div>
            """, unsafe_allow_html=True)
            
            # Get career details
            career_info = career_data[career_data["career"] == primary["Career"]].iloc[0]
            
            st.markdown(f"""
                <div class="career-card">
                    <h3>📋 Career Details</h3>
                    <p><strong>Required Skills:</strong> {career_info['skills']}</p>
                    <p><strong>Interest Areas:</strong> {career_info['interest']}</p>
                </div>
            """, unsafe_allow_html=True)
            
            # Show roadmap
            roadmap_items = career_info['roadmap'].split("→")
            show_roadmap(primary["Career"], roadmap_items)
            
            # Alternative careers
            st.markdown("### 🔄 Alternative Career Paths")
            alternatives = predictions.iloc[1:4]
            
            for idx, (_, alt) in enumerate(alternatives.iterrows(), 1):
                st.markdown(f"**{idx}. {alt['Career']}** - {alt['Match Score']:.1f}% match")

# ===================== MAIN APP =====================
show_header()

# Initialize session state
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    auth_page()
else:
    # Sidebar
    with st.sidebar:
        st.markdown(f"### 👤 {st.session_state.user_name}")
        st.divider()
        
        page = st.radio(
            "Navigation:",
            ["📍 Path Selection", "🎒 School Path", "🎓 College Path", "⚙️ Settings"],
            label_visibility="collapsed"
        )
        
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.logged_in = False
            st.rerun()
    
    # Main content
    if page == "📍 Path Selection":
        st.markdown("## Choose Your Path")
        st.write("Select whether you're currently in school or college to get personalized guidance.")
        
        st.divider()
        
        col1, col2 = st.columns(2, gap="large")
        
        with col1:
            st.markdown("""
                <div class="path-card">
                    <div style="font-size: 3em;">🎒</div>
                    <h2>School Student</h2>
                    <p>Choose your interests and discover courses aligned with future goals</p>
                </div>
            """, unsafe_allow_html=True)
            
            if st.button("Start School Path", use_container_width=True, key="school_btn"):
                st.session_state.selected_path = "school"
                st.rerun()
        
        with col2:
            st.markdown("""
                <div class="path-card">
                    <div style="font-size: 3em;">🎓</div>
                    <h2>College Student</h2>
                    <p>Get AI career recommendations based on your skills and interests</p>
                </div>
            """, unsafe_allow_html=True)
            
            if st.button("Start College Path", use_container_width=True, key="college_btn"):
                st.session_state.selected_path = "college"
                st.rerun()
    
    elif page == "🎒 School Path":
        school_path()
    
    elif page == "🎓 College Path":
        college_path()
    
    elif page == "⚙️ Settings":
        st.markdown("## Settings")
        
        users = load_users_db()
        user_data = users[st.session_state.user_email]
        
        st.markdown(f"**Name:** {user_data['name']}")
        st.markdown(f"**Email:** {st.session_state.user_email}")
        st.markdown(f"**Member Since:** {user_data['created']}")
        
        st.divider()
        
        if st.button("🗑️ Clear Assessment History", use_container_width=True):
            users[st.session_state.user_email]["assessments"] = []
            save_users_db(users)
            st.success("✅ Data cleared!")
        
        if st.button("❌ Delete Account", use_container_width=True):
            del users[st.session_state.user_email]
            save_users_db(users)
            st.session_state.logged_in = False
            st.success("Account deleted!")
            st.rerun()

st.divider()
st.markdown("""
    <p style="text-align: center; color: #999; margin-top: 40px; font-size: 0.9em;">
    <strong>Career Guidance AI | Professional Edition</strong><br>
    Offline-Enabled • AI-Powered • Production-Ready
    </p>
""", unsafe_allow_html=True)
