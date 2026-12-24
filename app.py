from datetime import datetime
import re
from urllib.parse import urlparse

import joblib
import pandas as pd
import streamlit as st

# --- PAGE SETUP ---
st.set_page_config(
    page_title="Phishing Detector",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="auto",
)


# --- LOAD SAVED MODELS (cached so it only loads once) ---
@st.cache_resource
def load_models():
    url_model = joblib.load("url_model.joblib")
    email_model = joblib.load("email_model.joblib")
    tfidf = joblib.load("tfidf_vectorizer.joblib")
    return url_model, email_model, tfidf


url_model, email_model, tfidf = load_models()

# --- HELPER FUNCTIONS (Exact same logic used in Colab) ---
SUSPICIOUS_WORDS = [
    "login",
    "signin",
    "verify",
    "secure",
    "account",
    "update",
    "banking",
    "confirm",
    "paypal",
    "free",
    "admin",
]

TRIGGER_WORDS = [
    "urgent",
    "suspended",
    "verify",
    "immediately",
    "password",
    "click",
    "bank",
    "account",
    "confirm",
    "winner",
    "prize",
    "expire",
]


def extract_url_features(url):
    parsed = urlparse(str(url))
    hostname = parsed.netloc
    return {
        "url_length": len(url),
        "hostname_length": len(hostname),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_at": url.count("@"),
        "num_question": url.count("?"),
        "num_slashes": url.count("/"),
        "num_digits": sum(c.isdigit() for c in url),
        "has_https": 1 if parsed.scheme == "https" else 0,
        "has_ip": 1 if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", hostname) else 0,
        "suspicious_word_count": sum(
            word in url.lower() for word in SUSPICIOUS_WORDS
        ),
    }


def clean_email_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def highlight_triggers(text, found_words):
    """Highlight matched trigger words inline using Streamlit Markdown."""
    escaped = re.sub(r"([\\`*_{}\[\]#$~><|])", r"\\\1", text)
    escaped = escaped.replace("\n", "  \n")
    if not found_words:
        return escaped

    pattern = r"\b(" + "|".join(re.escape(w) for w in found_words) + r")\b"
    return re.sub(
        pattern,
        lambda m: f":red-background[:red[**{m.group(0)}**]]",
        escaped,
        flags=re.IGNORECASE,
    )


# --- SAMPLE INPUTS FOR QUICK TESTING ---
SAMPLE_PHISHING_URL = "http://secure-paypal-login-verify.account-update.com/banking/confirm?id=8829104&user=admin"
SAMPLE_SAFE_URL = "https://www.wikipedia.org/wiki/Phishing"

SAMPLE_PHISHING_EMAIL = (
    "URGENT: Your bank account has been suspended due to suspicious activity. "
    "Click here immediately to verify your password and confirm your banking "
    "details before access expires."
)
SAMPLE_SAFE_EMAIL = (
    "Hi team, attached are the meeting notes from this afternoon. "
    "Let me know if you want to review the project timeline tomorrow morning at 10 AM."
)

# --- SESSION STATE ---
if "url_input" not in st.session_state:
    st.session_state.url_input = ""
if "email_input" not in st.session_state:
    st.session_state.email_input = ""
if "scan_history" not in st.session_state:
    st.session_state.scan_history = []


def add_to_history(scan_type, item_text, is_phishing, confidence):
    preview = item_text.replace("\n", " ").strip()
    if len(preview) > 65:
        preview = preview[:62] + "..."
    st.session_state.scan_history.insert(
        0,
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Type": scan_type,
            "Input": preview,
            "Result": "Phishing" if is_phishing else "Safe",
            "Confidence": f"{confidence:.1f}%",
        },
    )


def set_url_sample(value):
    st.session_state.url_input = value


def set_email_sample(value):
    st.session_state.email_input = value


# --- APP HEADER ---
st.title("Phishing website & email detector", icon=":material/shield:")
st.caption(
    "Analyze suspicious links using **URL feature analysis** or scan email text using **natural language processing (NLP)**."
)

# --- TWO TABS ---
tab1, tab2 = st.tabs([":material/link: URL Scanner", ":material/mail: Email Scanner"])

# ==================== TAB 1: URL SCANNER ====================
with tab1:
    st.subheader("Scan a website URL")

    with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
        user_url = st.text_input(
            "Paste a URL to check:",
            key="url_input",
            placeholder="e.g., http://secure-login-verify.com/account",
            width="stretch",
        )
        analyze_url = st.button(
            "Analyze URL",
            type="primary",
            icon=":material/search:",
            width="content",
            key="analyze_url_btn",
        )

    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.caption("Quick examples:", width="content")
        st.button(
            "Phishing URL",
            size="small",
            key="sample_phish_url_btn",
            on_click=set_url_sample,
            args=(SAMPLE_PHISHING_URL,),
        )
        st.button(
            "Legitimate URL",
            size="small",
            key="sample_safe_url_btn",
            on_click=set_url_sample,
            args=(SAMPLE_SAFE_URL,),
        )

    if analyze_url:
        if not user_url.strip():
            st.warning("Please enter a URL first.", icon=":material/warning:")
        else:
            features = extract_url_features(user_url.strip())
            features_df = pd.DataFrame([features])

            prediction = int(url_model.predict(features_df)[0])
            confidence = url_model.predict_proba(features_df)[0][prediction] * 100
            add_to_history("URL", user_url, prediction == 1, confidence)

            with st.container(border=True):
                if prediction == 1:
                    st.error(
                        f"This link appears to be a phishing URL (confidence: **{confidence:.1f}%**).",
                        title="Phishing detected",
                        icon=":material/gpp_bad:",
                    )
                else:
                    st.success(
                        f"This link appears to be legitimate (confidence: **{confidence:.1f}%**).",
                        title="Legitimate URL",
                        icon=":material/verified_user:",
                    )

                st.progress(
                    confidence / 100,
                    text=f"Model confidence: **{confidence:.1f}%**",
                )

                with st.grid(3, min_column_width=150, gap="small"):
                    st.metric(
                        "URL length",
                        f"{features['url_length']} chars",
                        border=True,
                        height="stretch",
                    )
                    st.metric(
                        "HTTPS",
                        "Yes" if features["has_https"] == 1 else "No",
                        border=True,
                        height="stretch",
                    )
                    st.metric(
                        "Suspicious words",
                        features["suspicious_word_count"],
                        border=True,
                        height="stretch",
                    )

            # Explainability: Show key clues found in the URL
            with st.expander("See URL feature breakdown", icon=":material/troubleshoot:"):
                flags = []
                if features["has_https"] == 0:
                    flags.append("Does not use HTTPS encryption.")
                if features["has_ip"] == 1:
                    flags.append("Uses a raw IP address instead of a domain name.")
                if features["url_length"] > 75:
                    flags.append(
                        f"Unusually long URL ({features['url_length']} characters)."
                    )
                if features["num_hyphens"] >= 3:
                    flags.append(
                        f"Contains multiple hyphens ({features['num_hyphens']})."
                    )
                if features["suspicious_word_count"] > 0:
                    flags.append(
                        f"Contains {features['suspicious_word_count']} suspicious keyword(s)."
                    )
                if features["num_at"] > 0:
                    flags.append(
                        "Contains an '@' symbol (often used to mask real destinations)."
                    )

                if flags:
                    for flag in flags:
                        st.markdown(f"- :orange[:material/warning:] {flag}")
                else:
                    st.markdown(
                        ":green[:material/check_circle:] No major structural red flags detected."
                    )

                st.dataframe(
                    features_df,
                    hide_index=True,
                    alt="Extracted numeric URL features evaluated by the URL phishing model",
                )

# ==================== TAB 2: EMAIL SCANNER ====================
with tab2:
    st.subheader("Scan email content")
    user_email = st.text_area(
        "Paste the email body here:",
        key="email_input",
        height=180,
        placeholder="e.g., URGENT: Your account has been suspended. Click here to verify your password...",
    )

    analyze_email = st.button(
        "Analyze email",
        type="primary",
        icon=":material/search:",
        key="analyze_email_btn",
    )

    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.caption("Quick examples:", width="content")
        st.button(
            "Phishing email",
            size="small",
            key="sample_phish_email_btn",
            on_click=set_email_sample,
            args=(SAMPLE_PHISHING_EMAIL,),
        )
        st.button(
            "Safe email",
            size="small",
            key="sample_safe_email_btn",
            on_click=set_email_sample,
            args=(SAMPLE_SAFE_EMAIL,),
        )

    if analyze_email:
        if not user_email.strip():
            st.warning("Please paste some email text first.", icon=":material/warning:")
        else:
            cleaned = clean_email_text(user_email)
            vectorized = tfidf.transform([cleaned])

            prediction = int(email_model.predict(vectorized)[0])
            confidence = email_model.predict_proba(vectorized)[0][prediction] * 100
            add_to_history("Email", user_email, prediction == 1, confidence)

            found_words = [w for w in TRIGGER_WORDS if w in cleaned.split()]

            with st.container(border=True):
                if prediction == 1:
                    st.error(
                        f"This message appears to be a phishing email (confidence: **{confidence:.1f}%**).",
                        title="Phishing email detected",
                        icon=":material/gpp_bad:",
                    )
                else:
                    st.success(
                        f"This message appears to be safe (confidence: **{confidence:.1f}%**).",
                        title="Safe email",
                        icon=":material/mark_email_read:",
                    )

                st.progress(
                    confidence / 100,
                    text=f"Model confidence: **{confidence:.1f}%**",
                )

            # Explainability: Highlight common phishing trigger words found
            with st.expander(
                "See detected trigger words", icon=":material/key:"
            ):
                if found_words:
                    badges = " ".join(f":red-badge[{w}]" for w in found_words)
                    st.markdown(f"**Common phishing trigger words found:** {badges}")
                    st.caption("Highlighted preview:")
                    with st.container(border=True):
                        st.markdown(highlight_triggers(user_email, found_words))
                else:
                    st.markdown(
                        ":green[:material/check_circle:] No common urgency or phishing trigger words found."
                    )

# --- RECENT SCANS LOG ---
if st.session_state.scan_history:
    st.space("small")
    with st.expander(
        f"Recent scans ({len(st.session_state.scan_history)})",
        icon=":material/history:",
    ):
        st.dataframe(
            pd.DataFrame(st.session_state.scan_history),
            hide_index=True,
            alt="Table of recent URL and email scans from this session",
        )

# --- SIDEBAR ---
total_scans = len(st.session_state.scan_history)
phishing_count = sum(
    1 for item in st.session_state.scan_history if item["Result"] == "Phishing"
)

with st.sidebar:
    st.subheader("About", icon=":material/shield:")
    st.write(
        "This tool detects phishing threats using two machine learning models:"
    )
    st.markdown(
        "- **URL Scanner:** Extracts 11 lexical features and classifies links with a Random Forest model.\n"
        "- **Email Scanner:** Cleans email text, applies TF-IDF vectorization, and predicts with Logistic Regression."
    )

    st.space("small")
    st.subheader("Session summary", icon=":material/bar_chart:")
    with st.grid(2, min_column_width=95, gap="small"):
        st.metric("Scans", total_scans, border=True, height="stretch")
        st.metric("Phishing", phishing_count, border=True, height="stretch")

    if total_scans > 0:
        if st.button(
            "Clear history",
            icon=":material/delete:",
            width="stretch",
            key="clear_history_btn",
        ):
            st.session_state.scan_history = []
            st.rerun()
