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

# Try to import optional AI libraries
try:
    from transformers import pipeline
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

# ===================== PAGE CONFIG =====================
st.set_page_config(
    page_title="Skillpath - AI Career Guidance",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    * { font-family: 'Poppins', sans-serif; }
    
    .header-banner {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 50px 20px;
        text-align: center;
        border-radius: 0;
        margin-bottom: 30px;
    }
    .header-banner h1 { font-size: 2.5em; margin: 0; text-shadow: 2px 2px 4px rgba(0,0,0,0.2); }
    
    .recommendation-box {
        background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
        padding: 25px;
        border-radius: 12px;
        border-left: 5px solid #667eea;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.1);
        margin: 20px 0;
    }
    
    .ai-insight { 
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        margin: 15px 0;
        font-weight: 500;
    }
    
    .career-card {
        background: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 15px rgba(0, 0, 0, 0.08);
        border-top: 4px solid #667eea;
        margin-bottom: 15px;
    }
    
    .skill-badge {
        background: #667eea;
        color: white;
        padding: 5px 12px;
        border-radius: 20px;
        font-size: 0.85em;
        display: inline-block;
        margin: 5px 3px 5px 0;
        font-weight: 600;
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

def save_assessment(username, career, score, skills, interests):
    """Save assessment to user history"""
    users = load_users_db()
    if username in users:
        if "assessments" not in users[username]:
            users[username]["assessments"] = []
        users[username]["assessments"].append({
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "career": career,
            "score": score,
            "skills": skills,
            "interests": interests
        })
        save_users_db(users)

# ===================== AI MODELS =====================
@st.cache_resource
def load_career_data():
    """Load career dataset"""
    return pd.read_csv("career_data.csv")

@st.cache_resource
def build_ml_model(data):
    """Build ML model for career matching"""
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

# ===================== AI ANALYSIS FUNCTIONS =====================
def analyze_skills_match(skills, interests, career):
    """AI-powered skill matching analysis"""
    career_skills = career_data[career_data["career"] == career]["skills"].values[0]
    
    user_skills = [s.strip().lower() for s in skills.split(",")]
    career_skill_list = [s.strip().lower() for s in career_skills.split(",")]
    
    matching = [s for s in user_skills if s in career_skill_list]
    missing = [s for s in career_skill_list if s not in user_skills]
    extra = [s for s in user_skills if s not in career_skill_list]
    
    match_pct = (len(matching) / len(career_skill_list) * 100) if career_skill_list else 0
    
    return {
        "match_percentage": match_pct,
        "matching_skills": matching,
        "missing_skills": missing,
        "extra_skills": extra
    }

def get_ai_recommendations(skills, interests):
    """Get career recommendations using AI"""
    user_input = skills + " " + interests
    X_transformed = ml_model.named_steps['tfidf'].transform([user_input])
    probabilities = ml_model.named_steps['clf'].predict_proba(X_transformed)[0]
    
    predictions = pd.DataFrame({
        "Career": ml_model.named_steps['clf'].classes_,
        "Match Score": probabilities * 100
    }).sort_values("Match Score", ascending=False)
    
    primary = predictions.iloc[0]
    alternatives = predictions.iloc[1:4]
    
    return primary, alternatives

def generate_learning_plan(career, missing_skills):
    """Generate personalized AI learning plan"""
    plan_text = f"""
    ### 📚 Personalized Learning Plan for {career}
    
    **Phase 1: Foundation (Months 1-2)**
    - Master fundamental concepts
    - Learn: {', '.join(missing_skills[:2]) if missing_skills else 'Core concepts'}
    - Complete 2-3 beginner courses
    
    **Phase 2: Development (Months 3-5)**
    - Build practical projects
    - Learn: {', '.join(missing_skills[2:4]) if len(missing_skills) > 2 else 'Advanced concepts'}
    - Create portfolio pieces
    
    **Phase 3: Specialization (Months 6+)**
    - Gain professional experience
    - Build 2-3 advanced projects
    - Network with industry professionals
    - Consider certifications
    """
    return plan_text

# ===================== AUTHENTICATION UI =====================
def auth_section():
    """Handle authentication"""
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        auth_mode = st.radio("Choose:", ["Login", "Register"], horizontal=True)
        
        if auth_mode == "Register":
            st.subheader("📝 Create New Account")
            reg_name = st.text_input("Full Name")
            reg_email = st.text_input("Email")
            reg_password = st.text_input("Password", type="password")
            reg_password_confirm = st.text_input("Confirm Password", type="password")
            
            if st.button("📌 Create Account", use_container_width=True):
                users = load_users_db()
                
                if reg_email in users:
                    st.error("❌ Email already registered!")
                elif reg_password != reg_password_confirm:
                    st.error("❌ Passwords don't match!")
                elif len(reg_password) < 6:
                    st.error("❌ Password must be at least 6 characters!")
                else:
                    users[reg_email] = {
                        "name": reg_name,
                        "password": hash_password(reg_password),
                        "created": datetime.now().strftime("%Y-%m-%d"),
                        "assessments": []
                    }
                    save_users_db(users)
                    st.success("✅ Account created! Please login.")
        
        else:  # Login
            st.subheader("🔐 Login to Your Account")
            login_email = st.text_input("Email")
            login_password = st.text_input("Password", type="password")
            
            if st.button("🚀 Login", use_container_width=True):
                users = load_users_db()
                
                if login_email in users and users[login_email]["password"] == hash_password(login_password):
                    st.session_state.logged_in = True
                    st.session_state.user_email = login_email
                    st.session_state.user_name = users[login_email]["name"]
                    st.success("✅ Login successful!")
                    st.rerun()
                else:
                    st.error("❌ Invalid email or password!")

# ===================== MAIN APP =====================
st.markdown("""
    <div class="header-banner">
        <h1>🎓 Skillpath - AI Career Guidance</h1>
        <p>⚡ Powered by Advanced Machine Learning & AI</p>
    </div>
""", unsafe_allow_html=True)

# Check login state
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    auth_section()
else:
    # Sidebar
    with st.sidebar:
        st.markdown(f"### 👤 {st.session_state.user_name}")
        st.divider()
        
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.logged_in = False
            st.rerun()
    
    # Main tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🤖 AI Assessment",
        "📊 Results",
        "🔍 Career Explorer",
        "📈 Progress",
        "⚙️ Settings"
    ])
    
    # ===== TAB 1: AI Assessment =====
    with tab1:
        st.markdown("## 🤖 Intelligent Career Assessment")
        st.write("Our AI analyzes your skills and interests to recommend the perfect career path.")
        
        st.divider()
        
        col1, col2 = st.columns(2, gap="large")
        
        with col1:
            st.markdown("### 💡 Your Skills")
            skills = st.text_area(
                "Enter your skills (comma-separated):",
                placeholder="Python, Data Analysis, Communication, Leadership...",
                height=120,
                label_visibility="collapsed"
            )
        
        with col2:
            st.markdown("### ❤️ Your Interests")
            interests = st.text_area(
                "What interests you most?:",
                placeholder="AI, Problem-solving, Innovation, Teaching, Design...",
                height=120,
                label_visibility="collapsed"
            )
        
        st.divider()
        
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            analyze_btn = st.button("🚀 Get AI Recommendations", use_container_width=True)
        
        if analyze_btn:
            if not skills.strip() or not interests.strip():
                st.error("❌ Please enter both skills and interests!")
            else:
                # Get recommendations
                primary, alternatives = get_ai_recommendations(skills, interests)
                
                # Analyze match
                analysis = analyze_skills_match(skills, interests, primary["Career"])
                
                # Display primary recommendation
                st.markdown('<div class="recommendation-box">', unsafe_allow_html=True)
                
                col1, col2 = st.columns([2, 1])
                with col1:
                    st.markdown(f"### 🎯 Top AI Match")
                    st.markdown(f"# {primary['Career']}")
                
                with col2:
                    st.metric("AI Confidence", f"{primary['Match Score']:.1f}%", 
                             delta="High Match" if primary['Match Score'] > 70 else "Good")
                
                st.markdown('</div>', unsafe_allow_html=True)
                
                # AI Insights
                st.markdown('<div class="ai-insight">', unsafe_allow_html=True)
                st.markdown("### 🧠 AI Analysis")
                
                if analysis['match_percentage'] > 75:
                    st.markdown(f"✨ **Excellent Match!** You have {len(analysis['matching_skills'])} key skills. Ready to excel!")
                elif analysis['match_percentage'] > 50:
                    st.markdown(f"📈 **Strong Foundation!** You have {len(analysis['matching_skills'])} required skills.")
                else:
                    st.markdown(f"🌱 **Growth Potential!** Develop {len(analysis['missing_skills'])} more skills.")
                
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Skill breakdown
                st.markdown("### 📊 Skill Analysis")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Match %", f"{analysis['match_percentage']:.0f}%")
                with col2:
                    st.metric("Have Skills", len(analysis['matching_skills']))
                with col3:
                    st.metric("To Learn", len(analysis['missing_skills']))
                
                # Skill details
                if analysis['matching_skills']:
                    st.markdown("**✅ Your Strengths:**")
                    for skill in analysis['matching_skills']:
                        st.markdown(f"<span class='skill-badge'>{skill}</span>", unsafe_allow_html=True)
                    st.write("")
                
                if analysis['missing_skills']:
                    st.markdown("**⬆️ Skills to Develop:**")
                    for skill in analysis['missing_skills']:
                        st.markdown(f"<span class='skill-badge'>{skill}</span>", unsafe_allow_html=True)
                    st.write("")
                
                # Learning plan
                st.markdown("---")
                st.markdown(generate_learning_plan(primary['Career'], analysis['missing_skills']))
                
                # Alternative careers
                st.markdown("### 🔄 Alternative Careers")
                for idx, (_, alt) in enumerate(alternatives.iterrows(), 1):
                    st.markdown(f"**{idx}. {alt['Career']}** - {alt['Match Score']:.1f}% match")
                
                # Save result
                if st.button("💾 Save This Assessment", use_container_width=True):
                    save_assessment(
                        st.session_state.user_email,
                        primary['Career'],
                        primary['Match Score'],
                        skills,
                        interests
                    )
                    st.success("✅ Assessment saved!")
    
    # ===== TAB 2: Results =====
    with tab2:
        st.markdown("## 📊 Your Assessment Results")
        
        users = load_users_db()
        user_data = users.get(st.session_state.user_email, {})
        assessments = user_data.get("assessments", [])
        
        if not assessments:
            st.info("📭 No assessments yet. Use the 'AI Assessment' tab to get started!")
        else:
            st.metric("Total Assessments", len(assessments))
            
            for idx, assessment in enumerate(reversed(assessments), 1):
                st.markdown('<div class="career-card">', unsafe_allow_html=True)
                
                col1, col2, col3 = st.columns([2, 1, 1])
                with col1:
                    st.markdown(f"### {assessment['career']}")
                    st.caption(f"Date: {assessment['date']}")
                with col2:
                    st.metric("AI Score", f"{assessment['score']:.1f}%")
                with col3:
                    if st.button("🔄 Compare", key=f"cmp_{idx}"):
                        st.info("Select another assessment to compare")
                
                st.markdown('</div>', unsafe_allow_html=True)
    
    # ===== TAB 3: Career Explorer =====
    with tab3:
        st.markdown("## 🔍 Explore All Careers")
        
        for _, career in career_data.iterrows():
            st.markdown('<div class="career-card">', unsafe_allow_html=True)
            
            col1, col2 = st.columns([2, 1])
            with col1:
                st.markdown(f"### {career['career']}")
                st.markdown(f"**Skills:** {career['skills']}")
                st.markdown(f"**Interests:** {career['interest']}")
            with col2:
                st.markdown("**Roadmap:**")
                for step in career['roadmap'].split("→"):
                    st.caption(f"→ {step.strip()}")
            
            st.markdown('</div>', unsafe_allow_html=True)
    
    # ===== TAB 4: Progress =====
    with tab4:
        st.markdown("## 📈 Your Career Journey")
        
        users = load_users_db()
        user_data = users.get(st.session_state.user_email, {})
        assessments = user_data.get("assessments", [])
        
        if assessments:
            df = pd.DataFrame(assessments)
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')
            
            st.line_chart(df.set_index('date')[['score']], use_container_width=True)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Latest Score", f"{assessments[-1]['score']:.1f}%")
            with col2:
                avg_score = df['score'].mean()
                st.metric("Average Score", f"{avg_score:.1f}%")
            with col3:
                st.metric("Total Assessments", len(assessments))
        else:
            st.info("No progress data yet. Complete assessments to track your journey!")
    
    # ===== TAB 5: Settings =====
    with tab5:
        st.markdown("## ⚙️ Account Settings")
        
        users = load_users_db()
        user_data = users[st.session_state.user_email]
        
        st.markdown(f"**Name:** {user_data['name']}")
        st.markdown(f"**Email:** {st.session_state.user_email}")
        st.markdown(f"**Member Since:** {user_data['created']}")
        
        st.divider()
        
        if st.button("🗑️ Clear All Assessments", use_container_width=True):
            users[st.session_state.user_email]["assessments"] = []
            save_users_db(users)
            st.success("✅ Assessments cleared!")

st.divider()
st.markdown("""
    <p style="text-align: center; color: #999; margin-top: 40px;">
    <strong>Skillpath AI v2.0</strong> | Powered by Advanced Machine Learning
    </p>
""", unsafe_allow_html=True)
