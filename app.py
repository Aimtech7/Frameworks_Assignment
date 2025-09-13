import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

st.title("CORD-19 Data Explorer")
st.write("An interactive app to explore COVID-19 research metadata")

@st.cache_data
def load_data():
    df = pd.read_csv("metadata.csv")
    df = df.dropna(subset=['title', 'abstract'])
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
    df = df.dropna(subset=['publish_time'])
    df['year'] = df['publish_time'].dt.year
    return df

df = load_data()

# --- Dataset Overview ---
st.subheader("Dataset Overview")
st.write(df.head())

# --- Year Range Filter ---
year_range = st.slider("Select year range", int(df['year'].min()), int(df['year'].max()), (2019, 2021))
filtered = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]

st.write(f"Showing {len(filtered)} papers between {year_range[0]} and {year_range[1]}")

# --- Publications by year ---
st.subheader("Publications by Year")
papers_per_year = filtered['year'].value_counts().sort_index()
fig, ax = plt.subplots()
sns.barplot(x=papers_per_year.index, y=papers_per_year.values, ax=ax, color="skyblue")
ax.set_title("Publications by Year")
st.pyplot(fig)

# --- Top Journals ---
st.subheader("Top Journals")
top_journals = filtered['journal'].value_counts().head(10)
st.bar_chart(top_journals)

# --- Word Cloud of Titles ---
st.subheader("Word Cloud of Titles")
titles = " ".join(filtered['title'].dropna())
wordcloud = WordCloud(width=800, height=400, background_color="white").generate(titles)
fig, ax = plt.subplots(figsize=(10,5))
ax.imshow(wordcloud, interpolation="bilinear")
ax.axis("off")
st.pyplot(fig)
