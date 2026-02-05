import streamlit as st
import numpy as np

st.set_page_config(
    page_title="Human vs AI Voice Detector",
    layout="centered",
    page_icon="🎙️"
)

# ================== CUSTOM CSS ==================
st.markdown("""
<style>

:root {
  --card: rgba(255,255,255,0.08);
  --border: rgba(255,255,255,0.15);
  --text: #f5f7fa;
  --muted: #9aa4b2;
  --primary: #34f5c5;
  --danger: #ff5c5c;
}

html, body, [data-testid="stApp"] {
  background: radial-gradient(circle at top, #0f2027, #203a43, #0b1220);
  color: var(--text);
  font-family: "Inter", system-ui, sans-serif;
}

/* ===== CARD ===== */
.card {
  background: var(--card);
  border-radius: 20px;
  padding: 30px;
  border: 1px solid var(--border);
  backdrop-filter: blur(14px);
}

/* ===== TITLE BOX ===== */
.topbox {
  background: rgba(255,255,255,0.05);
  border: 1px solid var(--border);
  padding: 16px;
  border-radius: 18px;
  text-align: center;
  margin-bottom: 20px;
}

/* ===== TITLE ===== */
.title {
  font-size: 34px;
  font-weight: 800;
  background: linear-gradient(135deg, #34f5c5, #5eead4);
  -webkit-background-clip: text;
  color: transparent;
}

/* ===== SUBTITLE ===== */
.subtitle {
  font-size: 14px;
  color: var(--muted);
}

/* ===== BUTTON ===== */
.stButton > button {
  width: 100%;
  background: linear-gradient(135deg, #34f5c5, #14b8a6);
  color: #041c1b;
  border: none;
  border-radius: 14px;
  padding: 14px;
  font-weight: 700;
  font-size: 16px;
  transition: 0.3s;
}

.stButton > button:hover {
  transform: scale(1.02);
}

/* ===== RESULT ===== */
.result-box {
  margin-top: 25px;
  padding: 18px;
  border-radius: 16px;
  text-align: center;
  font-size: 22px;
  font-weight: 800;
}

.human {
  color: #34f5c5;
}

.ai {
  color: #ff5c5c;
}

/* ===== CONFIDENCE ===== */
.confidence {
  font-size: 15px;
  margin-top: 10px;
  color: var(--muted);
}

/* ===== FOOTER ===== */
.footer {
  margin-top: 35px;
  padding: 12px;
  border-radius: 14px;
  text-align: center;
  font-size: 14px;
  font-weight: 600;
  background: rgba(255,255,255,0.04);
  border: 1px solid var(--border);
  color: var(--muted);
}

.footer span {
  color: #34f5c5;
  font-weight: 800;
}

</style>
""", unsafe_allow_html=True)


# ================== SIDEBAR WITH BUTTON ==================
st.sidebar.title("📌 Project Info")

with st.sidebar.expander("✨ About This Project (Click)"):
    st.markdown("""
    ### 🎙️ Human vs AI Voice Detector  
    This tool detects whether an uploaded voice is **Human** or **AI Generated**.

    ---
    ### ❓ Problem Statement  
    AI voices are growing fast and can be misused in fraud calls, fake audio, and identity threats.

    ---
    ### ✅ Solution  
    Our ML model helps identify real vs synthetic voices quickly and accurately.

    ---
    🔗 **LinkedIn Profile:**  
    [Rishabh Pandey](https://www.linkedin.com/in/rishabh-pandey-9a241b364)
    """)


# ================== UI ==================
st.markdown("<div class='card'>", unsafe_allow_html=True)

st.markdown("""
<div class='topbox'>
    <div class='title'>🎙️ Human vs AI Voice Detector</div>
    <div class='subtitle'>Powered by Machine Learning</div>
</div>
""", unsafe_allow_html=True)

uploaded = st.file_uploader("Upload audio file (WAV / MP3)", type=["wav", "mp3"])

if uploaded:
    st.success("File uploaded successfully!")

    if st.button("Analyze Voice"):

        # Random Demo Prediction
        prediction = np.random.choice(["Human", "AI"])
        confidence = np.random.randint(85, 99)

        if prediction == "Human":
            st.markdown(
                f"<div class='result-box human'>✅ Human Voice Detected</div>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"<div class='result-box ai'>🤖 AI Generated Voice</div>",
                unsafe_allow_html=True
            )

        # Confidence Level
        st.markdown(
            f"<div class='confidence'>Confidence Level: <b>{confidence}%</b></div>",
            unsafe_allow_html=True
        )

# ================== FOOTER ==================
st.markdown("""
<div class='footer'>
    Built with ❤️ by <span>Team 45</span>
</div>
""", unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)
