import streamlit as st
import pandas as pd
import json
from ticket_classifier import TicketClassifier
import warnings
warnings.filterwarnings("ignore")


# --------------------------
# PAGE CONFIG
# --------------------------
st.set_page_config(
    page_title="Ticket Classifier",
    page_icon="🎫",
    layout="wide"
)


# --------------------------
# CUSTOM CSS
# --------------------------
st.markdown("""
<style>

.main-title {
    text-align:center;
    padding:20px;
    border-radius:15px;
    background: linear-gradient(90deg,#667eea,#764ba2);
    color:white;
    font-size:38px;
    font-weight:bold;
    margin-bottom:25px;
}

.glass-card {
    background: rgba(255,255,255,0.15);
    backdrop-filter: blur(10px);
    padding:25px;
    border-radius:15px;
    box-shadow:0 8px 32px rgba(0,0,0,0.1);
    margin-bottom:20px;
}

.stButton > button {
    border-radius:10px;
    height:45px;
    width:100%;
    font-size:16px;
    font-weight:600;
}

.result-box {
    padding:15px;
    border-radius:12px;
    background: #f7f7f7;
    border-left:5px solid #667eea;
}

</style>
""", unsafe_allow_html=True)


# --------------------------
# SESSION STATE
# --------------------------
if "classifier" not in st.session_state:
    st.session_state.classifier = None
    st.session_state.is_trained = False


# --------------------------
# CLASS APP
# --------------------------
class TicketClassifierApp:

    def train_classifier(self):

        try:
            st.info("Training model...")

            classifier = TicketClassifier()

            df = classifier.load_data("tickets_dataset.csv")
            processed_df, feature_df = classifier.prepare_data(df)

            results = classifier.train_models(processed_df, feature_df)

            st.session_state.classifier = classifier
            st.session_state.is_trained = True

            st.success("Model Training Completed")

            col1, col2 = st.columns(2)

            if "issue_type" in results:
                col1.metric(
                    "Issue Type Accuracy",
                    f"{results['issue_type']['accuracy']:.3f}"
                )

            if "urgency_level" in results:
                col2.metric(
                    "Urgency Accuracy",
                    f"{results['urgency_level']['accuracy']:.3f}"
                )

        except Exception as e:
            st.error(f"Training Failed: {e}")


    def predict_ticket(self, text):

        if not st.session_state.is_trained:
            st.warning("Please train model first")
            return

        if not text.strip():
            st.warning("Enter ticket text")
            return

        classifier = st.session_state.classifier
        prediction = classifier.predict_ticket(text)

        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        col1.metric(
            "Issue Type",
            prediction["issue_type"],
            f"{prediction['issue_type_confidence']:.2f} confidence"
        )

        col2.metric(
            "Urgency Level",
            prediction["urgency_level"],
            f"{prediction['urgency_confidence']:.2f} confidence"
        )

        st.subheader("Extracted Entities")
        st.json(prediction["entities"])

        st.markdown("</div>", unsafe_allow_html=True)


    def batch_processing(self, file):

        if not st.session_state.is_trained:
            st.warning("Train model first")
            return

        if file is None:
            return

        df = pd.read_csv(file)

        classifier = st.session_state.classifier
        results = []

        for idx, row in df.iterrows():

            text = str(row["ticket_text"])
            prediction = classifier.predict_ticket(text)

            results.append({
                "Ticket ID": idx + 1,
                "Issue Type": prediction["issue_type"],
                "Urgency": prediction["urgency_level"],
                "Entities": json.dumps(prediction["entities"])
            })

        results_df = pd.DataFrame(results)

        st.success(f"Processed {len(results_df)} tickets")
        st.dataframe(results_df, use_container_width=True)


# --------------------------
# HEADER
# --------------------------
st.markdown(
    "<div class='main-title'>🎫 Customer Support Ticket Classifier</div>",
    unsafe_allow_html=True
)

app = TicketClassifierApp()


# --------------------------
# TABS
# --------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🤖 Model Training",
    "🎯 Single Prediction",
    "📊 Batch Processing",
    "ℹ️ About"
])


# --------------------------
# TRAIN TAB
# --------------------------
with tab1:

    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)

    st.subheader("Train Classification Models")

    if st.button("🚀 Train Models"):
        app.train_classifier()

    st.markdown("</div>", unsafe_allow_html=True)


# --------------------------
# SINGLE PREDICTION
# --------------------------
with tab2:

    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)

    ticket_text = st.text_area(
        "Enter Ticket Description",
        height=150,
        placeholder="Example: My product stopped working after 2 days..."
    )

    if st.button("🔮 Predict"):
        app.predict_ticket(ticket_text)

    st.markdown("</div>", unsafe_allow_html=True)


# --------------------------
# BATCH PROCESSING
# --------------------------
with tab3:

    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)

    file = st.file_uploader("Upload CSV", type=["csv"])

    if st.button("📈 Process Batch"):
        app.batch_processing(file)

    st.markdown("</div>", unsafe_allow_html=True)


# --------------------------
# ABOUT TAB
# --------------------------
with tab4:

    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)

    st.markdown("""
### Features
✔ Issue Classification  
✔ Urgency Prediction  
✔ Entity Extraction  
✔ Batch Processing  

### Models
• Random Forest  
• TF-IDF Vectorizer  

### Dataset
• 1000 Support Tickets  
• 7 Issue Types  
• 3 Urgency Levels  
""")

    st.markdown("</div>", unsafe_allow_html=True)
