import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# Load dataset
df = pd.read_csv("metadata.csv")

# --- Basic Exploration ---
print("Shape:", df.shape)
print(df.info())
print(df.head())
print("Missing values:\n", df.isnull().sum().head(15))
print("Statistics:\n", df.describe())

# --- Data Cleaning ---
df = df.dropna(subset=['title', 'abstract'])
df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
df = df.dropna(subset=['publish_time'])
df['year'] = df['publish_time'].dt.year
df['abstract_word_count'] = df['abstract'].apply(lambda x: len(str(x).split()))

# --- Analysis & Visualization ---
# Publications per year
year_counts = df['year'].value_counts().sort_index()
plt.figure(figsize=(8,5))
sns.barplot(x=year_counts.index, y=year_counts.values, color="skyblue")
plt.title("Publications by Year")
plt.xlabel("Year")
plt.ylabel("Count")
plt.show()

# Top 10 journals
top_journals = df['journal'].value_counts().head(10)
plt.figure(figsize=(8,5))
sns.barplot(y=top_journals.index, x=top_journals.values, color="lightgreen")
plt.title("Top Journals")
plt.xlabel("Number of Papers")
plt.ylabel("Journal")
plt.show()

# Word cloud of titles
titles = " ".join(df['title'].dropna())
wordcloud = WordCloud(width=800, height=400, background_color="white").generate(titles)
plt.figure(figsize=(10,5))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Word Cloud of Paper Titles")
plt.show()

# Distribution by source_x
if 'source_x' in df.columns:
    source_counts = df['source_x'].value_counts().head(10)
    plt.figure(figsize=(8,5))
    sns.barplot(y=source_counts.index, x=source_counts.values, color="salmon")
    plt.title("Top Sources of Papers")
    plt.xlabel("Count")
    plt.ylabel("Source")
    plt.show()
