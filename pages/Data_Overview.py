import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency

st.title("Titanic Data Overview")

@st.cache_data
def load_data():
    return pd.read_csv("data/titanic_cleaned.csv")
df = load_data()

st.subheader("Data Preview")
st.dataframe(df)
st.subheader("Summary Statistics")
st.write(df.describe(include='all'))

categorical_feats = ['pclass','sex','embarked','title']
selected_feat = st.selectbox("Select a categorical feature to analyze", categorical_feats)

df[selected_feat] = df[selected_feat].astype('category')
contingency = pd.crosstab(df[selected_feat], df['survived'])
st.dataframe(contingency)

chi2, p, dof, expected = chi2_contingency(contingency)
st.write(f"Chi-squared: {chi2:.2f}")
st.write(f"P-value: {p:.4f}")
if p < 0.05:
    st.success("The feature is significantly associated with survival (p < 0.05).")
else:    
    st.warning("The feature is not significantly associated with survival (p >= 0.05).")
    
fig, ax = plt.subplots()
sns.countplot(x=selected_feat, hue='survived', data=df, ax=ax)
st.pyplot(fig)
