import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CAT_COLS = ["Marital status", "Application mode", "Course",
            "Previous qualification", "Nacionality",
            "Mother's qualification", "Father's qualification",
            "Mother's occupation", "Father's occupation"]


@st.cache_resource
def train():
    df = pd.read_csv("data.csv", sep=";")
    df.columns = df.columns.str.strip()
    df = df.drop_duplicates()
    y = (df["Target"] == "Dropout").astype(int)
    raw = df.drop(columns="Target")

    # typical values for fields that are not on the form
    defaults = raw.median()
    for c in CAT_COLS:
        defaults[c] = raw[c].mode()[0]

    X = pd.get_dummies(raw, columns=CAT_COLS, drop_first=True, dtype=int)
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(scaler.fit_transform(X_train), y_train)
    return model, scaler, X.columns, defaults


model, scaler, columns, defaults = train()

st.title("Student Dropout Risk Predictor")
st.caption("An early-warning aid for advisors. It should not be used to make decisions on its own.")

s = defaults.copy()
s["Age at enrollment"] = st.slider("Age at enrollment", 17, 60, 20)
s["Admission grade"] = st.slider("Admission grade", 95, 190, 125)
s["Curricular units 1st sem (approved)"] = st.slider("1st sem units passed", 0, 10, 5)
s["Curricular units 1st sem (grade)"] = st.slider("1st sem grade", 0.0, 20.0, 12.0)
s["Curricular units 2nd sem (approved)"] = st.slider("2nd sem units passed", 0, 10, 5)
s["Curricular units 2nd sem (grade)"] = st.slider("2nd sem grade", 0.0, 20.0, 12.0)
s["Tuition fees up to date"] = int(st.radio("Tuition fees up to date", ["Yes", "No"]) == "Yes")
s["Scholarship holder"] = int(st.radio("Scholarship holder", ["No", "Yes"]) == "Yes")
s["Debtor"] = int(st.radio("Debtor", ["No", "Yes"]) == "Yes")

if st.button("Predict"):
    row = pd.DataFrame([s])
    row[CAT_COLS] = row[CAT_COLS].astype(int)
    row = pd.get_dummies(row, columns=CAT_COLS).reindex(columns=columns, fill_value=0)
    prob = model.predict_proba(scaler.transform(row))[0, 1]

    st.metric("Dropout probability", f"{prob * 100:.1f}%")
    if prob < 0.30:
        st.success("Low Risk")
    elif prob < 0.60:
        st.warning("Medium Risk")
    else:
        st.error("High Risk")
