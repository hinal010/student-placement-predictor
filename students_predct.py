import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# ---------- PAGE SETTING ----------
st.set_page_config(page_title="Placement Predictor", layout="wide")

# ---------- CUSTOM CSS ----------
st.markdown("""
<style>

.main-title{
font-size:45px;
font-weight:bold;
text-align:center;
color:#2E86C1;
}

.section-title{
font-size:28px;
font-weight:bold;
margin-top:20px;
}

</style>
""", unsafe_allow_html=True)

st.markdown("""
<h1 style='
text-align: center;
font-size: 40px;
color: #2563EB;
margin-bottom: 30px;
font-weight: 800;
'>
🎓 Student Placement Prediction Dashboard
</h1>
""", unsafe_allow_html=True)

# ---------- LOAD DATA ----------
df = pd.read_csv("student_academic_placement_performance_dataset.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head(50), use_container_width=True)

# ---------- DATA PREPROCESS ----------
df = df.drop(["student_id","salary_package_lpa"], axis=1)

le = LabelEncoder()
df["gender"] = le.fit_transform(df["gender"])
df["extracurricular_activities"] = le.fit_transform(df["extracurricular_activities"])
df["placement_status"] = le.fit_transform(df["placement_status"])

x = df.drop("placement_status", axis=1)
y = df["placement_status"]

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

# model = LogisticRegression()
# model.fit(x_train,y_train)
model = RandomForestClassifier()
model.fit(x_train, y_train)


pred = model.predict(x_test)

accuracy = accuracy_score(y_test,pred)

# ---------- METRIC CARDS ----------
col1,col2,col3 = st.columns(3)

col1.metric("Dataset Rows", len(df))
col2.metric("Features", len(x.columns))
col3.metric("Model Accuracy", f"{round(accuracy*100,2)}%")

# ---------- SIDEBAR INPUT ----------
st.sidebar.title("Student Input Panel")

gender = st.sidebar.selectbox("Gender",["Male","Female"])
ssc = st.sidebar.slider("SSC Percentage",0,100,50)
hsc = st.sidebar.slider("HSC Percentage",0,100,50)
degree = st.sidebar.slider("Degree Percentage",0,100,50)
cgpa = st.sidebar.slider("CGPA",0.0,10.0,5.0)
exam = st.sidebar.slider("Entrance Exam Score",0,100,50)
tech = st.sidebar.slider("Technical Skill Score",0,100,50)
soft = st.sidebar.slider("Soft Skill Score",0,100,50)
intern = st.sidebar.slider("Internship Count",0,10,0)
projects = st.sidebar.slider("Live Projects",0,20,0)
exp = st.sidebar.slider("Work Experience (months)",0,60,0)
cert = st.sidebar.slider("Certifications",0,20,0)
attendance = st.sidebar.slider("Attendance %",0,100,75)
backlogs = st.sidebar.slider("Backlogs",0,10,0)
extra = st.sidebar.selectbox("Extracurricular Activities",["Yes","No"])

# convert values
gender = 1 if gender=="Male" else 0
extra = 1 if extra=="Yes" else 0

# ---------- PREDICTION ----------
st.subheader("Prediction Result")

if st.sidebar.button("Predict Placement"):

    input_data=[[gender,ssc,hsc,degree,cgpa,exam,tech,soft,
                 intern,projects,exp,cert,attendance,backlogs,extra]]

    prediction=model.predict(input_data)

    if prediction[0]==1:
        st.success("✅ Student is likely to be PLACED")
    else:
        st.error("❌ Student is NOT likely to be placed")

# ---------- FILTER TABLES ----------
col1,col2 = st.columns(2)

with col1:
    st.subheader("Placed Students")
    placed=df[df["placement_status"]==1]
    st.dataframe(placed.head(30), use_container_width=True)

with col2:
    st.subheader("High CGPA Students (>8)")
    high=df[df["cgpa"]>8]
    st.dataframe(high.head(30), use_container_width=True)

# ---------- CHARTS DASHBOARD ----------
st.subheader("Dataset Analytics")

df50=df.head(50)

numeric=df50.select_dtypes(include="number")

charts=list(numeric.columns)

cols=st.columns(4)

i=0

for col in charts:

    fig,ax=plt.subplots()

    ax.plot(df50[col])

    ax.set_title(col)

    cols[i].pyplot(fig)

    i+=1

    if i==4:
        cols=st.columns(4)
        i=0