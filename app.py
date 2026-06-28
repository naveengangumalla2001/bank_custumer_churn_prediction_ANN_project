
import streamlit as st
import pandas as pd
import joblib
from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.main {background-color:#f6f8fc;}
.block-container {padding-top:1rem;}
.metric-card{
background:#ffffff;
padding:15px;
border-radius:12px;
box-shadow:0 2px 10px rgba(0,0,0,.08);
}
.big-title{
font-size:40px;
font-weight:700;
color:#0f62fe;
}
.small{
color:gray;
}
.stButton>button{
background:#0f62fe;
color:white;
border-radius:10px;
height:50px;
width:100%;
font-size:18px;
font-weight:bold;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    model = load_model("ann_model.keras")
    preprocessor = joblib.load("preprocessor.pkl")
    return model, preprocessor

model, preprocessor = load_assets()

st.markdown('<p class="big-title">🏦 Customer Churn Prediction using ANN</p>', unsafe_allow_html=True)
st.markdown('<p class="small">Predict whether a customer is likely to leave the bank using a trained Artificial Neural Network.</p>', unsafe_allow_html=True)

c1,c2,c3 = st.columns(3)
with c1:
    st.markdown('<div class="metric-card"><h4>Model</h4><h3>ANN</h3></div>', unsafe_allow_html=True)
with c2:
    st.markdown('<div class="metric-card"><h4>Problem</h4><h3>Binary Classification</h3></div>', unsafe_allow_html=True)
with c3:
    st.markdown('<div class="metric-card"><h4>Target</h4><h3>Exited</h3></div>', unsafe_allow_html=True)

st.sidebar.header("📋 Customer Details")

creditscore = st.sidebar.slider("Credit Score",300,900,650)
geography = st.sidebar.selectbox("Geography",["france","germany","spain"])
gender = st.sidebar.selectbox("Gender",["male","female"])
age = st.sidebar.slider("Age",18,100,35)
tenure = st.sidebar.slider("Tenure",0,10,5)
balance = st.sidebar.number_input("Balance",0.0,300000.0,50000.0)
numofproducts = st.sidebar.selectbox("Products",[1,2,3,4])
hascrcard = st.sidebar.selectbox("Credit Card",[0,1])
isactivemember = st.sidebar.selectbox("Active Member",[0,1])
estimatedsalary = st.sidebar.number_input("Estimated Salary",0.0,250000.0,50000.0)
complain = st.sidebar.selectbox("Complaint",[0,1])
satisfaction = st.sidebar.slider("Satisfaction Score",1,5,3)
cardtype = st.sidebar.selectbox("Card Type",["diamond","gold","platinum","silver"])
points = st.sidebar.slider("Points Earned",0,1000,500)

if st.sidebar.button("🚀 Predict Customer"):

    sample = pd.DataFrame({
        "creditscore":[creditscore],
        "geography":[geography],
        "gender":[gender],
        "age":[age],
        "tenure":[tenure],
        "balance":[balance],
        "numofproducts":[numofproducts],
        "hascrcard":[hascrcard],
        "isactivemember":[isactivemember],
        "estimatedsalary":[estimatedsalary],
        "complain":[complain],
        "satisfaction score":[satisfaction],
        "card type":[cardtype],
        "point earned":[points]
    })

    X = preprocessor.transform(sample)
    prob = float(model.predict(X, verbose=0)[0][0])

    st.divider()
    st.subheader("Prediction Result")

    col1,col2 = st.columns(2)

    with col1:
        if prob >= 0.5:
            st.error("🔴 High Risk Customer")
            st.progress(min(int(prob*100),100))
        else:
            st.success("🟢 Loyal Customer")
            st.progress(min(int((1-prob)*100),100))

    with col2:
        st.metric("Churn Probability", f"{prob:.2%}")
        st.metric("Stay Probability", f"{1-prob:.2%}")

    st.subheader("Customer Summary")
    st.dataframe(sample, use_container_width=True)

st.divider()
st.caption("Developed using Streamlit • TensorFlow • Scikit-learn • ANN")
