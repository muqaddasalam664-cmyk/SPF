import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Page Configuration
st.set_page_config(
    page_title="Student Performance Dashboard",
    page_icon="🎓",
    layout="wide"
)

# 2. Load & Clean Data
@st.cache_data
def load_data():
    df = pd.read_csv("StudentPerformanceFactors.csv")
    df['Teacher_Quality'] = df['Teacher_Quality'].fillna(df['Teacher_Quality'].mode()[0])
    df['Parental_Education_Level'] = df['Parental_Education_Level'].fillna(df['Parental_Education_Level'].mode()[0])
    df['Distance_from_Home'] = df['Distance_from_Home'].fillna(df['Distance_from_Home'].mode()[0])
    return df

df = load_data()

# 3. Sidebar Filters
st.sidebar.header("🔍 Filter Students Data")

school_filter = st.sidebar.multiselect(
    "Select School Type:",
    options=df["School_Type"].unique(),
    default=df["School_Type"].unique()
)

parental_filter = st.sidebar.multiselect(
    "Parental Involvement:",
    options=["Low", "Medium", "High"],
    default=["Low", "Medium", "High"]
)

resources_filter = st.sidebar.multiselect(
    "Access to Resources:",
    options=["Low", "Medium", "High"],
    default=["Low", "Medium", "High"]
)

# Apply Filters
filtered_df = df[
    (df["School_Type"].isin(school_filter)) &
    (df["Parental_Involvement"].isin(parental_filter)) &
    (df["Access_to_Resources"].isin(resources_filter))
]

# 4. Main Header & KPIs
st.title("🎓 Student Performance Factors — Analytics Dashboard")
st.markdown("Interactive Exploratory Data Analysis covering key academic & environmental factors.")

# Safety check agar saare filters uncheck ho jayein
if filtered_df.empty:
    st.warning("⚠️ Please select at least one filter option from the sidebar to view data.")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Students", f"{len(filtered_df):,}")
col2.metric("Average Exam Score", f"{filtered_df['Exam_Score'].mean():.1f}")
col3.metric("Avg Study Hours / Week", f"{filtered_df['Hours_Studied'].mean():.1f} hrs")
col4.metric("Average Attendance", f"{filtered_df['Attendance'].mean():.1f}%")

st.divider()

# 5. Tabs for Organized Storytelling (5 Questions)
tab1, tab2, tab3, tab4 = st.tabs([
    "📚 Study & Attendance (Q1 & Q2)",
    "🏠 Support & Resources (Q3)",
    "🏫 School & Tutoring (Q4)",
    "🔥 Top Predictors & Data (Q5)"
])

# --- TAB 1: Q1 & Q2 ---
with tab1:
    st.subheader("Q1 & Q2: Impact of Study Hours and Attendance on Exam Score")
    c1, c2 = st.columns(2)

    with c1:
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        sns.regplot(
            data=filtered_df, x='Hours_Studied', y='Exam_Score',
            scatter_kws={'alpha': 0.25, 'color': '#2b5c8f'},
            line_kws={'color': '#e63946'}, ax=ax1
        )
        ax1.set_title("Q1: Hours Studied vs Exam Score")
        st.pyplot(fig1)

    with c2:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.regplot(
            data=filtered_df, x='Attendance', y='Exam_Score',
            scatter_kws={'alpha': 0.25, 'color': '#2a9d8f'},
            line_kws={'color': '#e63946'}, ax=ax2
        )
        ax2.set_title("Q2: Attendance (%) vs Exam Score")
        st.pyplot(fig2)

# --- TAB 2: Q3 ---
with tab2:
    st.subheader("Q3: Role of Parental Involvement & Access to Resources")
    c1, c2 = st.columns(2)
    order = ['Low', 'Medium', 'High']

    with c1:
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        sns.boxplot(
            data=filtered_df, x='Parental_Involvement', y='Exam_Score',
            order=order, hue='Parental_Involvement', palette='Set2', legend=False, ax=ax3
        )
        ax3.set_title("Exam Score by Parental Involvement")
        st.pyplot(fig3)

    with c2:
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        sns.boxplot(
            data=filtered_df, x='Access_to_Resources', y='Exam_Score',
            order=order, hue='Access_to_Resources', palette='Set2', legend=False, ax=ax4
        )
        ax4.set_title("Exam Score by Access to Resources")
        st.pyplot(fig4)

# --- TAB 3: Q4 ---
with tab3:
    st.subheader("Q4: School Type Comparison & Tutoring Effect")
    c1, c2 = st.columns(2)

    with c1:
        fig5, ax5 = plt.subplots(figsize=(6, 4))
        sns.barplot(
            data=filtered_df, x='School_Type', y='Exam_Score',
            hue='School_Type', palette='coolwarm', legend=False, ax=ax5
        )
        ax5.set_ylim(60, 72)
        ax5.set_title("Average Exam Score: Public vs Private")
        st.pyplot(fig5)

    with c2:
        fig6, ax6 = plt.subplots(figsize=(6, 4))
        sns.lineplot(
            data=filtered_df, x='Tutoring_Sessions', y='Exam_Score',
            marker='o', color='purple', ax=ax6
        )
        ax6.set_title("Exam Score Trend by Tutoring Sessions")
        st.pyplot(fig6)

# --- TAB 4: Q5 & Raw Data ---
with tab4:
    st.subheader("Q5: Top Numerical Predictors of Exam Score")
    c1, c2 = st.columns([1.4, 1])

    numeric_df = filtered_df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    with c1:
        fig7, ax7 = plt.subplots(figsize=(8, 5))
        sns.heatmap(corr, annot=True, cmap='Blues', fmt='.2f', ax=ax7)
        ax7.set_title("Correlation Heatmap")
        st.pyplot(fig7)

    with c2:
        st.markdown("**Correlation with Exam Score (Highest to Lowest):**")
        corr_target = corr['Exam_Score'].sort_values(ascending=False).reset_index()
        corr_target.columns = ['Feature', 'Correlation']
        st.dataframe(corr_target, use_container_width=True, hide_index=True)

    with st.expander("📄 View Filtered Dataset Preview"):
        st.dataframe(filtered_df.head(50), use_container_width=True)
        