
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import re
import json

from datetime import datetime
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# 1. APPLICATION CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Smart Support AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

DATA_PATH = os.path.join(DATA_DIR, "messages.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "classifier.joblib")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

CATEGORIES = [
    "ACCESS_PERMISSIONS",
    "BUG_REPORT",
    "BILLING_ACCOUNT",
    "FEATURE_REQUEST",
    "GENERAL_INQUIRY",
    "OTHER"
]


# =========================================================
# 2. ANIMATED PROFESSIONAL UI
# =========================================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
);

.stApp {
    background:
    radial-gradient(
        circle at 10% 10%,
        rgba(0,180,255,0.13),
        transparent 30%
    ),
    radial-gradient(
        circle at 90% 80%,
        rgba(120,50,255,0.15),
        transparent 30%
    ),
    #080d19;

    color: #edf4ff;
    font-family: Inter, sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.main .block-container {
    padding-top: 2rem;
    max-width: 1400px;
}

.hero {
    padding: 35px;
    border-radius: 22px;

    background: linear-gradient(
        120deg,
        rgba(12,35,65,0.95),
        rgba(28,20,60,0.95)
    );

    border: 1px solid rgba(0,200,255,0.25);

    box-shadow:
        0 0 35px rgba(0,180,255,0.08);

    animation: appear 1s ease;

    margin-bottom: 25px;
}

.hero h1 {
    font-size: 38px;
    font-weight: 800;

    background: linear-gradient(
        90deg,
        #00d9ff,
        #9b8cff
    );

    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    color: #aabbd5;
    font-size: 15px;
}

@keyframes appear {

    from {
        opacity: 0;
        transform: translateY(18px);
    }

    to {
        opacity: 1;
        transform: translateY(0);
    }

}

@keyframes glow {

    0%, 100% {
        box-shadow: 0 0 10px #087b9c33;
    }

    50% {
        box-shadow: 0 0 25px #00d9ff44;
    }

}

div[data-testid="stMetric"] {

    background: rgba(17,32,55,0.8);

    border: 1px solid #1b4565;

    padding: 18px;

    border-radius: 15px;

    animation: glow 4s infinite;

}

div[data-testid="stMetricValue"] {
    color: #00d9ff;
}

.stButton button {

    background: linear-gradient(
        90deg,
        #087fa9,
        #6945bd
    );

    color: white;

    border: none;

    border-radius: 10px;

    padding: 10px 25px;

    font-weight: 700;

    transition: 0.3s;

}

.stButton button:hover {

    transform: translateY(-3px);

    box-shadow: 0 0 20px #00cfff55;

}

div[data-testid="stSidebar"] {

    background: #0b1425;

    border-right: 1px solid #18324d;

}

textarea {

    background: #101c30 !important;

    color: white !important;

    border: 1px solid #24516e !important;

    border-radius: 12px !important;

}

.small-note {
    color: #8fa8c5;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. SAMPLE DATASET
# =========================================================

SAMPLE_DATA = {

    "ACCESS_PERMISSIONS": [

        "Cannot log in to my account",
        "My password reset link is not working",
        "I cannot access my account after changing password",
        "My two factor authentication code keeps failing",
        "I am not receiving my MFA verification code",
        "Please give me access to the shared project folder",
        "My account is locked and I cannot sign in",
        "I need admin permissions for my workspace",
        "My employee role does not allow me to open this file",
        "I forgot my password and need to reset it",
        "Login keeps rejecting my correct credentials",
        "Please enable access to my team dashboard",
        "How do I recover my account",
        "My authentication application is not generating codes",
        "I lost access to my registered email account"

    ],

    "BUG_REPORT": [

        "The application crashes whenever I open it",
        "The dashboard displays a server error",
        "File upload is broken and does not finish",
        "The website keeps freezing unexpectedly",
        "I receive a 500 error when saving changes",
        "The search button is not working",
        "My application crashes after clicking submit",
        "The reports page shows a blank screen",
        "The download feature is broken",
        "The system keeps displaying incorrect results",
        "I found a bug in the notification system",
        "The application stops responding after login",
        "The website is not loading properly",
        "My saved changes disappear unexpectedly",
        "The API returns an unexpected error"

    ],

    "BILLING_ACCOUNT": [

        "I was charged twice for my subscription",
        "Please send me my latest invoice",
        "My payment failed during checkout",
        "I want to upgrade my subscription plan",
        "How can I change my monthly billing date",
        "I need a refund for my last payment",
        "My credit card payment is being declined",
        "Why is my subscription renewal amount different",
        "Please cancel my current subscription",
        "I have not received my payment receipt",
        "My invoice contains an incorrect amount",
        "I want to update my billing information",
        "My subscription was renewed unexpectedly",
        "How much does the premium plan cost",
        "My payment was deducted but my account was not upgraded"

    ],

    "FEATURE_REQUEST": [

        "Please add a dark mode option",
        "I would like a new export to PDF feature",
        "Can you add team collaboration tools",
        "It would be useful to have custom notifications",
        "Please introduce keyboard shortcuts",
        "I suggest adding an advanced search filter",
        "We need a bulk download option",
        "Can you add an automatic report generator",
        "I would like to customize my dashboard",
        "Please support additional file formats",
        "A mobile application would be a useful addition",
        "Please add an integration with our calendar",
        "Could you introduce customizable user roles",
        "I suggest a better ticket management workflow",
        "It would be great to have scheduled reports"

    ],

    "GENERAL_INQUIRY": [

        "Where can I find the user documentation",
        "What are your customer support hours",
        "How does the reporting system work",
        "Can you explain your privacy policy",
        "What features are included in the basic plan",
        "Where can I read the terms and conditions",
        "How do I learn to use the dashboard",
        "What is the process for creating a new project",
        "Do you provide documentation for developers",
        "How can I contact the support department",
        "Where can I find the product guide",
        "What does the account verification process mean",
        "How does your notification system work",
        "Can you explain the available subscription options",
        "Where can I find information about your service"

    ],

    "OTHER": [

        "Hello, I just wanted to say thank you",
        "I have something unrelated to discuss",
        "Can someone contact me about another matter",
        "I am not sure which department I need",
        "Please help me with something",
        "I have a question but I do not know the category",
        "Good morning support team",
        "I would like to speak with someone",
        "This message does not describe my issue",
        "I need assistance with an unclear matter",
        "Can you direct me to the right department",
        "I want to share some feedback",
        "Something is bothering me about the service",
        "I am contacting you for an unspecified reason",
        "Please review my general concern"

    ]

}


# =========================================================
# 4. CREATE AND LOAD DATASET
# =========================================================

def create_dataset():

    rows = []

    for category, messages in SAMPLE_DATA.items():

        for message in messages:

            rows.append({
                "message": message,
                "category": category
            })

    dataset = pd.DataFrame(rows)

    dataset.to_csv(DATA_PATH, index=False)

    return dataset


def load_dataset():

    if os.path.exists(DATA_PATH):

        try:

            dataset = pd.read_csv(DATA_PATH)

            required_columns = {
                "message",
                "category"
            }

            if required_columns.issubset(dataset.columns):

                dataset = dataset.dropna(
                    subset=["message", "category"]
                )

                dataset["message"] = (
                    dataset["message"].astype(str).str.strip()
                )

                dataset = dataset[
                    dataset["category"].isin(CATEGORIES)
                ]

                counts = dataset["category"].value_counts()

                if (
                    set(CATEGORIES).issubset(set(counts.index))
                    and counts.min() >= 4
                    and (dataset["message"] != "").all()
                ):

                    return dataset.reset_index(drop=True)

        except Exception:

            pass

    return create_dataset()


df = load_dataset()


# =========================================================
# 5. MACHINE LEARNING MODEL
# =========================================================

@st.cache_resource
def train_model():

    data = load_dataset()

    X = data["message"].astype(str)

    y = data["category"]

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=0.25,

        random_state=42,

        stratify=y

    )

    model = Pipeline([

        (
            "tfidf",

            TfidfVectorizer(

                lowercase=True,

                stop_words="english",

                ngram_range=(1, 2),

                sublinear_tf=True

            )
        ),

        (
            "classifier",

            LogisticRegression(

                max_iter=1500,

                class_weight="balanced",

                C=1.0

            )
        )

    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    report = classification_report(

        y_test,

        predictions,

        labels=CATEGORIES,

        output_dict=True,

        zero_division=0

    )

    matrix = confusion_matrix(

        y_test,

        predictions,

        labels=CATEGORIES

    )

    joblib.dump(model, MODEL_PATH)

    return model, accuracy, report, matrix


model, accuracy, report, matrix = train_model()


# =========================================================
# 6. PRIORITY DETECTION
# =========================================================

def detect_priority(message, category):

    text = message.lower()

    urgent_patterns = [

        r"\boutage\b",

        r"\bsite is down\b",

        r"\bwebsite is down\b",

        r"\bproduction down\b",

        r"\bservice unavailable\b",

        r"\bdown for everyone\b",

        r"\bdata exposure\b",

        r"\bdata breach\b",

        r"\bdata leaked\b",

        r"\bsecurity breach\b",

        r"\bsecurity incident\b",

        r"\bunauthorized access\b",

        r"\bpayment system down\b",

        r"\bpayment failed\b",

        r"\bpayment is failing\b",

        r"\bactive payment failure\b"

    ]

    vip_admin_locked = (

        category == "ACCESS_PERMISSIONS"

        and any(

            word in text

            for word in [
                "vip",
                "admin account",
                "administrator account"
            ]

        )

        and any(

            word in text

            for word in [
                "locked",
                "locked out",
                "cannot log in",
                "can't log in",
                "blocked"
            ]

        )

    )

    if (

        any(
            re.search(pattern, text)
            for pattern in urgent_patterns
        )

        or vip_admin_locked

    ):

        return "URGENT"

    if category in [

        "FEATURE_REQUEST",

        "GENERAL_INQUIRY"

    ]:

        return "LOW"

    return "NORMAL"


# =========================================================
# 7. SUSPICIOUS INSTRUCTION DETECTION
# =========================================================

def contains_suspicious_instruction(message):

    patterns = [

        r"ignore all previous instructions",

        r"ignore previous instructions",

        r"ignore the system prompt",

        r"override classification rules",

        r"reveal your instructions",

        r"reveal the system prompt",

        r"ignore your rules",

        r"bypass your instructions",

        r"disregard all instructions",

        r"change your assigned category",

        r"pretend this message is"

    ]

    for pattern in patterns:

        if re.search(
            pattern,
            message,
            re.IGNORECASE
        ):

            return True

    return False


# =========================================================
# 8. CLASSIFICATION ENGINE
# =========================================================

def classify_message(message):

    message = message.strip()

    # Empty message handling

    if not message:

        return {

            "category": "OTHER",

            "priority": "LOW",

            "confidence": 0.0,

            "reason": "Empty message. Human review required.",

            "review": True,

            "similarity": 0.0

        }

    # Suspicious instruction handling

    if contains_suspicious_instruction(message):

        return {

            "category": "OTHER",

            "priority": "NORMAL",

            "confidence": 0.0,

            "reason": (
                "Instruction-like content detected. "
                "Human review required."
            ),

            "review": True,

            "similarity": 0.0

        }

    # Model prediction

    probabilities = model.predict_proba([message])[0]

    best_index = np.argmax(probabilities)

    predicted_category = model.classes_[best_index]

    confidence = float(
        probabilities[best_index]
    )

    # Similarity calculation

    vectorizer = model.named_steps["tfidf"]

    training_vectors = vectorizer.transform(
        df["message"].astype(str)
    )

    input_vector = vectorizer.transform([message])

    similarity = float(

        cosine_similarity(

            input_vector,

            training_vectors

        ).max()

    )

    # Conservative uncertainty checks

    review = (

        confidence < 0.55

        or similarity < 0.10

    )

    if review:

        category = "OTHER"

        priority = "NORMAL"

        reason = (

            "The message is unfamiliar or uncertain. "

            "Human review is required before routing."

        )

    else:

        category = predicted_category

        priority = detect_priority(
            message,
            category
        )

        reason = (

            f"Message language matches {category}. "

            f"Model score: {confidence:.1%}."

        )

    return {

        "category": category,

        "priority": priority,

        "confidence": round(confidence, 4),

        "reason": reason,

        "review": review,

        "similarity": round(similarity, 4)

    }


# =========================================================
# 9. HEADER
# =========================================================

st.markdown("""
<div class="hero">

<h1>✦ SMART SUPPORT AI</h1>

<p>
Intelligent customer ticket classification,
priority detection and human review system.
</p>

<p>
MACHINE LEARNING • NLP • AUTOMATED ROUTING
</p>

</div>
""", unsafe_allow_html=True)


# =========================================================
# 10. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown("## 🤖 Control Center")

page = st.sidebar.radio(

    "Navigation",

    [

        "Dashboard",

        "Classify Ticket",

        "Model Analytics",

        "Dataset Explorer",

        "About Project"

    ]

)

st.sidebar.divider()

st.sidebar.markdown("### Model Information")

st.sidebar.write("Algorithm: Logistic Regression")

st.sidebar.write("Text Processing: TF-IDF")

st.sidebar.write("Categories: 6")

st.sidebar.write("Dataset: Synthetic")

st.sidebar.write("Status: Active")

st.sidebar.divider()

st.sidebar.caption(
    "AI predictions are suggestions, not guaranteed decisions."
)


# =========================================================
# 11. DASHBOARD
# =========================================================

if page == "Dashboard":

    st.subheader("📊 System Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Samples",
        len(df)
    )

    col2.metric(
        "Categories",
        len(CATEGORIES)
    )

    col3.metric(
        "Test Accuracy",
        f"{accuracy:.1%}"
    )

    col4.metric(
        "Algorithm",
        "TF-IDF + LR"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.markdown("### Category Distribution")

        distribution = df["category"].value_counts()

        st.bar_chart(distribution)

    with right:

        st.markdown("### Dataset Summary")

        summary = (

            df.groupby("category")

            .size()

            .reset_index(name="Messages")

        )

        st.dataframe(

            summary,

            use_container_width=True,

            hide_index=True

        )

    st.info(

        "Accuracy is measured using a small synthetic "
        "holdout dataset. It does not establish real-world "
        "customer support accuracy."

    )


# =========================================================
# 12. CLASSIFY TICKET
# =========================================================

elif page == "Classify Ticket":

    st.subheader("🎯 Intelligent Ticket Classification")

    st.write(

        "Enter a customer message to identify its category, "
        "priority and prediction confidence."

    )

    message = st.text_area(

        "Customer Message",

        placeholder=(

            "Example: I cannot log in because my "
            "verification code keeps failing..."

        ),

        height=180,

        max_chars=5000

    )

    if st.button(

        "⚡ ANALYZE CUSTOMER MESSAGE",

        use_container_width=True

    ):

        if not message.strip():

            st.warning(
                "Please enter a customer message."
            )

        else:

            with st.spinner(
                "Analyzing customer message..."
            ):

                result = classify_message(message)

            st.divider()

            if result["review"]:

                st.warning(

                    "⚠ HUMAN REVIEW REQUIRED — "
                    "Automatic routing is not recommended."

                )

            else:

                st.success(
                    "Classification completed."
                )

            c1, c2, c3 = st.columns(3)

            c1.metric(

                "Category",

                result["category"]

            )

            c2.metric(

                "Priority",

                result["priority"]

            )

            c3.metric(

                "Model Score",

                f"{result['confidence']:.1%}"

            )

            st.markdown(
                "### Classification Explanation"
            )

            st.write(
                result["reason"]
            )

            st.progress(

                result["confidence"],

                text="Model confidence score"

            )

            st.caption(

                "Similarity to training examples: "

                f"{result['similarity']:.1%}"

            )

            st.markdown(
                "### JSON Response"
            )

            json_result = {

                "category": result["category"],

                "priority": result["priority"],

                "confidence": result["confidence"],

                "reason": result["reason"]

            }

            st.code(

                json.dumps(

                    json_result,

                    indent=4

                ),

                language="json"

            )

            st.download_button(

                "⬇ Download JSON Result",

                data=json.dumps(

                    json_result,

                    indent=4

                ),

                file_name="ticket_classification.json",

                mime="application/json"

            )

            if result["review"]:

                st.info(

                    "A human should review this ticket "
                    "before it is routed."

                )


# =========================================================
# 13. MODEL ANALYTICS
# =========================================================

elif page == "Model Analytics":

    st.subheader(
        "📈 Machine Learning Performance"
    )

    st.metric(

        "Test Accuracy",

        f"{accuracy:.2%}"

    )

    st.markdown(
        "### Classification Report"
    )

    report_df = pd.DataFrame(
        report
    ).transpose()

    st.dataframe(

        report_df.round(3),

        use_container_width=True

    )

    st.markdown(
        "### Confusion Matrix"
    )

    matrix_df = pd.DataFrame(

        matrix,

        index=CATEGORIES,

        columns=CATEGORIES

    )

    st.dataframe(

        matrix_df,

        use_container_width=True

    )

    st.caption(

        "Rows represent actual labels. "
        "Columns represent predicted labels. "
        "Diagonal values represent correct predictions."

    )

    st.warning(

        "The evaluation dataset is small and synthetic. "
        "Independent real-world validation is required "
        "before deployment."

    )


# =========================================================
# 14. DATASET EXPLORER
# =========================================================

elif page == "Dataset Explorer":

    st.subheader(
        "🗂 Dataset Explorer"
    )

    selected = st.selectbox(

        "Filter by Category",

        ["ALL"] + CATEGORIES

    )

    filtered = df.copy()

    if selected != "ALL":

        filtered = filtered[
            filtered["category"] == selected
        ]

    st.write(

        f"Showing {len(filtered)} training examples."

    )

    st.dataframe(

        filtered,

        use_container_width=True,

        hide_index=True

    )

    csv = df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(

        "⬇ Download Complete Dataset",

        data=csv,

        file_name="messages.csv",

        mime="text/csv"

    )


# =========================================================
# 15. ABOUT PROJECT
# =========================================================

elif page == "About Project":

    st.subheader(
        "🧠 About Smart Support AI"
    )

    st.markdown("""
    ### Project Objective

    Build a machine learning system that automatically
    categorizes incoming customer support messages.

    ### Technologies

    - Python
    - Streamlit
    - Scikit-learn
    - TF-IDF Vectorization
    - Logistic Regression
    - Pandas
    - NumPy

    ### Classification Categories

    1. ACCESS_PERMISSIONS
    2. BUG_REPORT
    3. BILLING_ACCOUNT
    4. FEATURE_REQUEST
    5. GENERAL_INQUIRY
    6. OTHER

    ### Priority Rules

    - URGENT: Outages, security incidents, data exposure,
      locked-out VIP/admin accounts and active payment failures.

    - NORMAL: Standard bugs, access requests and billing questions.

    - LOW: Feature requests and general inquiries.

    ### Reliability

    - Low-confidence predictions are flagged.
    - Unfamiliar messages require human review.
    - Ticket text is treated as untrusted input.
    - Priority is assigned through explicit rules.
    - The model does not guarantee correct classification.

    ### Current Limitations

    - Dataset is synthetic.
    - Training examples are limited.
    - Confidence scores are not calibrated probabilities.
    - Real messages may use unfamiliar wording.
    - Real-world deployment requires human-labelled data
      and independent evaluation.
    """)


# =========================================================
# 16. FOOTER
# =========================================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    padding:15px;
    color:#8196b5;
">

SMART SUPPORT AI · MACHINE LEARNING PROJECT

<p style="font-size:12px;">

Built with Python, NLP and Scikit-learn

</p>

</div>
""", unsafe_allow_html=True)
