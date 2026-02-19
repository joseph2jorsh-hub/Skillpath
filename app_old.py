import streamlit as st
import pandas as pd
import json
import os
import hashlib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from datetime import datetime

# Try to import transformers for local NLP (optional, for advanced features)
try:
    from transformers import pipeline
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
import os
import json
from datetime import datetime
import hashlib

# Page Configuration
st.set_page_config(
    page_title="Skillpath - Career AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS with Modern Design
st.markdown("""
    <style>
    * {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }
    
    .main {
        padding: 0;
    }
    
    .header-banner {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 60px 20px;
        border-radius: 0;
        text-align: center;
        margin-bottom: 40px;
    }
    
    .header-banner h1 {
        font-size: 3em;
        font-weight: 700;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    .header-banner p {
        font-size: 1.2em;
        margin-top: 10px;
        opacity: 0.95;
    }
    
    .recommendation-box {
        background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
        padding: 30px;
        border-radius: 15px;
        border-left: 5px solid #667eea;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.1);
        margin: 20px 0;
    }
    
    .roadmap-box {
        background: linear-gradient(135deg, #00b38615 0%, #00d6a415 100%);
        padding: 30px;
        border-radius: 15px;
        border-left: 5px solid #00b386;
        box-shadow: 0 4px 15px rgba(0, 179, 134, 0.1);
        margin: 20px 0;
    }
    
    .career-card {
        background: white;
        padding: 25px;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
        border-top: 4px solid #667eea;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        margin-bottom: 20px;
    }
    
    .career-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.12);
    }
    
    .metric-box {
        background: white;
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.08);
        border-top: 4px solid #764ba2;
    }
    
    .roadmap-step {
        display: flex;
        align-items: center;
        margin: 15px 0;
        padding: 15px;
        background: white;
        border-radius: 8px;
        border-left: 4px solid #667eea;
    }
    
    .roadmap-step-number {
        background: #667eea;
        color: white;
        width: 40px;
        height: 40px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: bold;
        margin-right: 15px;
        flex-shrink: 0;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: #f5f5f7;
        padding: 10px;
        border-radius: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 10px 20px;
        border-radius: 8px;
        font-weight: 600;
        color: #666;
    }
    
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background-color: white;
        color: #667eea;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
    }
    
    </style>
""", unsafe_allow_html=True)

# ===== DATA MANAGEMENT =====
@st.cache_resource
def load_career_data():
    """Load career database"""
    return pd.read_csv("career_data.csv")

@st.cache_resource
def build_model(data):
    """Build ML model for career recommendations"""
    data_copy = data.copy()
    data_copy["features"] = data_copy["skills"] + " " + data_copy["interest"]
    X = data_copy["features"]
    y = data_copy["career"]
    
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", MultinomialNB())
    ])
    model.fit(X, y)
    return model

def load_users_db():
    """Load user database from local file"""
    if os.path.exists("users.json"):
        with open("users.json", "r") as f:
            return json.load(f)
    return {}

def save_users_db(users):
    """Save user database locally"""
    with open("users.json", "w") as f:
        json.dump(users, f, indent=4)

def hash_password(password):
    """Hash password for security"""
    return hashlib.sha256(password.encode()).hexdigest()

def load_user_progress(username):
    """Load user's progress from local file"""
    filename = f"users/{username}_progress.json"
    if os.path.exists(filename):
        with open(filename, "r") as f:
            return json.load(f)
    return {
        "registration_complete": False,
        "path_selected": None,
        "assessments": [],
        "career_recommendations": []
    }

def save_user_progress(username, progress):
    """Save user's progress locally"""
    os.makedirs("users", exist_ok=True)
    filename = f"users/{username}_progress.json"
    with open(filename, "w") as f:
        json.dump(progress, f, indent=4)

# Initialize session state
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.current_user = None
    st.session_state.user_progress = None

# Load data
career_data = load_career_data()
model = build_model(career_data)

# ===== LOGIN/REGISTRATION PAGE =====
if not st.session_state.logged_in:
    st.markdown("""
        <div class="header-banner">
            <h1>🎓 Skillpath</h1>
            <p>AI-Powered Career Guidance System</p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("## Welcome to Skillpath")
        
        auth_tab1, auth_tab2 = st.tabs(["📝 Login", "✍️ Register"])
        
        # LOGIN TAB
        with auth_tab1:
            username = st.text_input("Username", key="login_user")
            password = st.text_input("Password", type="password", key="login_pass")
            
            if st.button("🔓 Login", use_container_width=True):
                users = load_users_db()
                if username in users and users[username]["password"] == hash_password(password):
                    st.session_state.logged_in = True
                    st.session_state.current_user = username
                    st.session_state.user_progress = load_user_progress(username)
                    st.success(f"✅ Welcome back, {username}!")
                    st.rerun()
                else:
                    st.error("❌ Invalid username or password!")
        
        # REGISTER TAB
        with auth_tab2:
            new_username = st.text_input("Create Username", key="reg_user")
            new_email = st.text_input("Email Address", key="reg_email")
            new_password = st.text_input("Create Password", type="password", key="reg_pass")
            confirm_password = st.text_input("Confirm Password", type="password", key="reg_confirm")
            
            if st.button("✍️ Register", use_container_width=True):
                users = load_users_db()
                
                if not new_username or not new_email or not new_password:
                    st.error("❌ Please fill all fields!")
                elif new_username in users:
                    st.error("❌ Username already exists!")
                elif new_password != confirm_password:
                    st.error("❌ Passwords don't match!")
                else:
                    users[new_username] = {
                        "email": new_email,
                        "password": hash_password(new_password),
                        "created_at": datetime.now().isoformat()
                    }
                    save_users_db(users)
                    
                    # Create user progress file
                    initial_progress = {
                        "registration_complete": True,
                        "path_selected": None,
                        "assessments": [],
                        "career_recommendations": []
                    }
                    save_user_progress(new_username, initial_progress)
                    
                    st.success("✅ Account created! Please login.")

else:
    # ===== MAIN APP (After Login) =====
    st.markdown("""
        <div class="header-banner">
            <h1>🎓 Skillpath</h1>
            <p>Welcome, <b>{}</b>! Discover Your Perfect Career Path with AI</p>
        </div>
    """.format(st.session_state.current_user), unsafe_allow_html=True)
    
    # Sidebar for logout and navigation
    with st.sidebar:
        st.markdown(f"### 👤 {st.session_state.current_user}")
        
        if st.button("🚪 Logout"):
            st.session_state.logged_in = False
            st.session_state.current_user = None
            st.session_state.user_progress = None
            st.rerun()
        
        st.divider()
    
    # Main Navigation Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["🏠 Home", "📋 Assessment", "🎯 Recommendations", "📚 Career Explorer", "⚙️ Settings"])
    
    # ===== TAB 1: HOME =====
    with tab1:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("### 👋 Welcome to Your Career Journey!")
            st.write("""
            Skillpath helps you discover your ideal career path using AI-powered analysis.
            
            **Complete your journey:**
            """)
            
            user_prog = st.session_state.user_progress
            
            # Progress indicators
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("✅ **Step 1: Select Your Path**" if user_prog["path_selected"] else "⏳ **Step 1: Select Your Path**")
                st.caption("School or College student?")
            
            with col_b:
                st.markdown("✅ **Step 2: Complete Assessment**" if len(user_prog["assessments"]) > 0 else "⏳ **Step 2: Complete Assessment**")
                st.caption("Share your skills & interests")
        
        with col2:
            st.markdown("### 📊 Your Stats")
            st.metric("Total Assessments", len(st.session_state.user_progress["assessments"]))
            st.metric("Career Matches", len(st.session_state.user_progress["career_recommendations"]))
        
        st.divider()
        
        # Quick Start
        st.markdown("### 🚀 Quick Start")
        
        if not st.session_state.user_progress["path_selected"]:
            st.info("👉 First, select your educational path in the **Assessment** tab.")
        else:
            st.success(f"✅ Your path: **{st.session_state.user_progress['path_selected']}**")
    
    # ===== TAB 2: ASSESSMENT =====
    with tab2:
        st.markdown("### 📋 Career Path Selection & Assessment")
        
        # Step 1: Path Selection
        if not st.session_state.user_progress["path_selected"]:
            st.markdown("#### Step 1: What is your current education level?")
            
            path_col1, path_col2 = st.columns(2)
            
            with path_col1:
                if st.button("🎓 School Student", use_container_width=True, key="school_path"):
                    st.session_state.user_progress["path_selected"] = "School"
                    save_user_progress(st.session_state.current_user, st.session_state.user_progress)
                    st.rerun()
            
            with path_col2:
                if st.button("🏫 College/University Student", use_container_width=True, key="college_path"):
                    st.session_state.user_progress["path_selected"] = "College"
                    save_user_progress(st.session_state.current_user, st.session_state.user_progress)
                    st.rerun()
        
        else:
            path = st.session_state.user_progress["path_selected"]
            st.success(f"✅ Path Selected: **{path}**")
            
            st.divider()
            st.markdown("#### Step 2: Tell us about yourself")
            
            # Path-specific questions
            if path == "School":
                interests = st.text_area(
                    "What are your main interests? (e.g., science, art, coding, sports)",
                    placeholder="e.g., Science, Technology, Creative Writing, Mathematics",
                    height=100
                )
                
                subjects = st.multiselect(
                    "What are your favorite subjects?",
                    ["Mathematics", "Science", "English", "History", "Arts", "Computer Science", "Other"]
                )
                
                career_field_choice = None
                
            else:  # College
                st.markdown("**What is your chosen field?**")
                
                field_col1, field_col2, field_col3 = st.columns(3)
                
                with field_col1:
                    if st.button("🔧 Engineering", use_container_width=True, key="eng_field"):
                        st.session_state.career_field = "Engineering"
                
                with field_col2:
                    if st.button("🏥 Medicine", use_container_width=True, key="med_field"):
                        st.session_state.career_field = "Medicine"
                
                with field_col3:
                    if st.button("⚖️ Law", use_container_width=True, key="law_field"):
                        st.session_state.career_field = "Law"
                
                if "career_field" in st.session_state:
                    st.info(f"Selected: **{st.session_state.career_field}**")
                    
                    interests = st.text_area(
                        "What are your skills and interests?",
                        placeholder="e.g., Python, Problem Solving, AI, Web Development",
                        height=100
                    )
                    
                    career_field_choice = st.session_state.career_field
                else:
                    interests = ""
                    career_field_choice = None
            
            # Get Recommendation Button
            if st.button("🎯 Get Career Recommendation", use_container_width=True, type="primary"):
                if not interests.strip():
                    st.error("❌ Please enter your interests!")
                else:
                    user_input = interests
                    prediction = model.predict([user_input])[0]
                    
                    X_transformed = model.named_steps['tfidf'].transform([user_input])
                    probabilities = model.named_steps['clf'].predict_proba(X_transformed)[0]
                    
                    score = probabilities.max() * 100
                    roadmap = career_data[career_data["career"] == prediction]["roadmap"].values[0]
                    
                    # Save assessment
                    assessment = {
                        "timestamp": datetime.now().isoformat(),
                        "path": path,
                        "interests": interests,
                        "career": prediction,
                        "score": float(score)
                    }
                    
                    st.session_state.user_progress["assessments"].append(assessment)
                    
                    if prediction not in [r["career"] for r in st.session_state.user_progress["career_recommendations"]]:
                        st.session_state.user_progress["career_recommendations"].append({
                            "career": prediction,
                            "score": float(score),
                            "roadmap": roadmap
                        })
                    
                    save_user_progress(st.session_state.current_user, st.session_state.user_progress)
                    st.success("✅ Assessment completed!")
                    st.rerun()
    
    # ===== TAB 3: RECOMMENDATIONS =====
    with tab3:
        st.markdown("### 🎯 Your Career Recommendations")
        
        recommendations = st.session_state.user_progress["career_recommendations"]
        
        if not recommendations:
            st.info("📭 Complete an assessment in the **Assessment** tab to get recommendations.")
        else:
            for idx, rec in enumerate(recommendations):
                st.markdown('<div class="recommendation-box">', unsafe_allow_html=True)
                
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    st.markdown(f"### {rec['career']}")
                    st.markdown(f"**Match Score:** {rec['score']:.1f}%")
                
                with col2:
                    st.metric("Match", f"{rec['score']:.0f}%")
                
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Roadmap with visual steps
                st.markdown("#### 📌 Learning Roadmap")
                
                steps = rec['roadmap'].split("→")
                cols = st.columns(len(steps))
                
                for step_idx, (col, step) in enumerate(zip(cols, steps)):
                    with col:
                        st.markdown(f"""
                        <div class="roadmap-step">
                            <div class="roadmap-step-number">{step_idx + 1}</div>
                            <div>{step.strip()}</div>
                        </div>
                        """, unsafe_allow_html=True)
                
                st.divider()
    
    # ===== TAB 4: CAREER EXPLORER =====
    with tab4:
        st.markdown("### 📚 Explore Career Paths")
        
        selected_career = st.selectbox(
            "Browse careers:",
            ["All Careers"] + list(career_data["career"].unique()),
            label_visibility="collapsed"
        )
        
        filtered_careers = career_data if selected_career == "All Careers" else career_data[career_data["career"] == selected_career]
        
        for idx, row in filtered_careers.iterrows():
            st.markdown('<div class="career-card">', unsafe_allow_html=True)
            
            st.markdown(f"### {row['career']}")
            st.markdown(f"**Required Skills:** {row['skills']}")
            st.markdown(f"**Interest Area:** {row['interest']}")
            
            st.markdown("**Learning Path:**")
            for step_idx, step in enumerate(row['roadmap'].split("→"), 1):
                st.caption(f"{step_idx}. {step.strip()}")
            
            st.markdown('</div>', unsafe_allow_html=True)
    
    # ===== TAB 5: SETTINGS =====
    with tab5:
        st.markdown("### ⚙️ Account Settings")
        
        st.write(f"**Username:** {st.session_state.current_user}")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🗑️ Clear All Data", use_container_width=True):
                st.session_state.user_progress = {
                    "registration_complete": True,
                    "path_selected": None,
                    "assessments": [],
                    "career_recommendations": []
                }
                save_user_progress(st.session_state.current_user, st.session_state.user_progress)
                st.success("✅ All data cleared!")
                st.rerun()
        
        with col2:
            if st.button("🚪 Logout", use_container_width=True):
                st.session_state.logged_in = False
                st.session_state.current_user = None
                st.rerun()
