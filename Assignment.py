# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from datetime import datetime
import re
from collections import Counter
import io

# Set up the page with a friendly title and layout
st.set_page_config(
    page_title="CORD-19 Data Explorer",
    page_icon=":microscope:",
    layout="wide"
)

# Welcome message and introduction to the app
st.title("CORD-19 Research Dataset Explorer")
st.write("""
Welcome to the CORD-19 Explorer! This interactive tool helps you dive into the COVID-19 Open Research Dataset, 
which contains thousands of scholarly articles about COVID-19 and coronavirus research. 
Use the sidebar to navigate between different sections of analysis.
""")

# Sidebar for easy navigation between sections
st.sidebar.title("Explore the Data")
section = st.sidebar.radio(
    "Choose a section to explore:",
    ["Data Overview", "Data Cleaning", "Publication Trends", 
     "Journal Analysis", "Title Word Analysis", "About This Project"]
)

# Load data with caching to speed up future runs
@st.cache_data
def load_data():
    try:
        # Try to load the dataset - we'll use low_memory to handle large files better
        df = pd.read_csv('metadata.csv', low_memory=False)
        return df
    except FileNotFoundError:
        # If the file isn't found, we'll use sample data so the app still works
        st.warning("""
        Oops! We couldn't find the metadata.csv file in this directory. 
        Make sure you've downloaded it from Kaggle and placed it in the same folder as this app.
        For now, we'll show you some sample data so you can still explore the app's features.
        """)
        
        # Creating some sample data to demonstrate the app's capabilities
        sample_data = {
            'title': ['COVID-19 transmission patterns', 'Vaccine development for SARS-CoV-2', 
                     'Clinical characteristics of coronavirus patients', 'Social distancing effectiveness',
                     'Remdesivir treatment outcomes', 'Mask efficacy against viral spread'],
            'abstract': ['Study of how COVID-19 spreads in communities', 
                        'Research on vaccine candidates for coronavirus',
                        'Analysis of patient symptoms and outcomes',
                        'Evaluation of social distancing measures',
                        'Clinical trial results for antiviral treatment',
                        'Experimental study on face mask effectiveness'],
            'publish_time': ['2020-03-15', '2020-04-20', '2020-02-28', '2020-05-10', '2020-06-15', '2020-07-22'],
            'journal': ['Journal of Medical Virology', 'Vaccine', 'Lancet', 'PNAS', 'NEJM', 'Science'],
            'authors': ['Smith J, et al.', 'Johnson A, et al.', 'Lee C, et al.', 'Garcia M, et al.', 'Wang L, et al.', 'Kim S, et al.'],
            'url': ['http://example.com/1', 'http://example.com/2', 'http://example.com/3', 
                   'http://example.com/4', 'http://example.com/5', 'http://example.com/6']
        }
        return pd.DataFrame(sample_data)

# Load our data right when the app starts
df = load_data()

# First section: Getting to know the dataset
if section == "Data Overview":
    st.header("Getting to Know the Dataset")
    
    st.subheader("First Impressions")
    st.write(f"Our dataset contains {df.shape[0]} research papers with {df.shape[1]} pieces of information about each one.")
    
    # Let users peek at the actual data
    if st.checkbox("Show me the first few papers in the dataset"):
        st.dataframe(df.head())
    
    # Technical details for those who want them
    if st.checkbox("Show technical details about the dataset structure"):
        buffer = io.StringIO()
        df.info(buf=buffer)
        s = buffer.getvalue()
        st.text(s)
    
    # Summary of what's in the dataset
    st.subheader("What's in This Dataset?")
    col_info = pd.DataFrame({
        'Column Name': df.columns,
        'Data Type': df.dtypes,
        'Non-Null Count': df.count(),
        'Null Count': df.isnull().sum()
    })
    st.dataframe(col_info)
    
    # Showing where we're missing information
    st.subheader("Missing Information")
    missing = df.isnull().sum().reset_index()
    missing.columns = ['Column', 'Missing Count']
    missing['Percentage'] = (missing['Missing Count'] / len(df)) * 100
    st.dataframe(missing)
    
    # Basic numbers about the dataset
    st.subheader("By the Numbers")
    st.write(df.describe())

# Second section: Cleaning up the data
elif section == "Data Cleaning":
    st.header("Cleaning Up the Data")
    
    st.subheader("Starting Point")
    st.write(f"We begin with {df.shape[0]} papers and {df.shape[1]} pieces of information about each.")
    
    # Dealing with missing information
    st.subheader("Handling Missing Information")
    
    # Finding columns with lots of missing data
    missing_percent = (df.isnull().sum() / len(df)) * 100
    high_missing = missing_percent[missing_percent > 50].index.tolist()
    
    st.write("These columns are missing more than half their data:")
    st.write(high_missing)
    
    # Letting users decide how to handle missing data
    if st.checkbox("Remove columns with more than 50% missing data"):
        df_cleaned = df.drop(columns=high_missing)
        st.write(f"After cleaning: {df_cleaned.shape[0]} papers, {df_cleaned.shape[1]} pieces of information")
    else:
        df_cleaned = df.copy()
    
    # Working with publication dates
    st.subheader("Making Sense of Publication Dates")
    
    # A helper function to extract years from different date formats
    def extract_year(date_str):
        try:
            if isinstance(date_str, str):
                # Looking for four-digit years in the date strings
                year_match = re.search(r'(\d{4})', date_str)
                if year_match:
                    return int(year_match.group(1))
            return np.nan
        except:
            return np.nan
    
    # Creating a new column with just the publication year
    df_cleaned['year'] = df_cleaned['publish_time'].apply(extract_year)
    
    # Showing when these papers were published
    year_counts = df_cleaned['year'].value_counts().sort_index()
    st.write("Here's when these papers were published:")
    st.bar_chart(year_counts)
    
    # Analyzing the abstracts
    st.subheader("Looking at Abstracts")
    df_cleaned['abstract_word_count'] = df_cleaned['abstract'].apply(
        lambda x: len(str(x).split()) if pd.notnull(x) else 0
    )
    
    # Showing how long abstracts tend to be
    st.write("Most abstracts are this long:")
    fig, ax = plt.subplots()
    ax.hist(df_cleaned[df_cleaned['abstract_word_count'] > 0]['abstract_word_count'], bins=50)
    ax.set_xlabel('Word Count')
    ax.set_ylabel('Number of Abstracts')
    ax.set_title('How Long Are Research Abstracts?')
    st.pyplot(fig)
    
    # Showing our cleaned-up data
    st.subheader("Our Cleaned Dataset")
    st.dataframe(df_cleaned.head())
    
    # Saving our progress for the next sections
    st.session_state.df_cleaned = df_cleaned

# Third section: How research changed over time
elif section == "Publication Trends":
    st.header("How COVID-19 Research Changed Over Time")
    
    # Using our cleaned data if we have it
    if 'df_cleaned' in st.session_state:
        df_cleaned = st.session_state.df_cleaned
    else:
        # If not, we'll clean it on the fly
        df_cleaned = df.copy()
        df_cleaned['year'] = df_cleaned['publish_time'].apply(
            lambda x: int(re.search(r'(\d{4})', str(x)).group(1)) if pd.notnull(x) and re.search(r'(\d{4})', str(x)) else np.nan
        )
    
    # Let users focus on specific years
    min_year = int(df_cleaned['year'].min()) if not df_cleaned['year'].isnull().all() else 2019
    max_year = int(df_cleaned['year'].max()) if not df_cleaned['year'].isnull().all() else 2022
    
    year_range = st.slider(
        "Focus on papers published between these years:",
        min_value=min_year,
        max_value=max_year,
        value=(min_year, max_year)
    )
    
    # Filtering to just the years users selected
    filtered_data = df_cleaned[
        (df_cleaned['year'] >= year_range[0]) & 
        (df_cleaned['year'] <= year_range[1])
    ]
    
    # Showing how many papers were published each year
    st.subheader("Papers Published Each Year")
    yearly_counts = filtered_data['year'].value_counts().sort_index()
    st.bar_chart(yearly_counts)
    
    # Showing the cumulative total over time
    st.subheader("Total Papers Published Over Time")
    cumulative = yearly_counts.sort_index().cumsum()
    st.line_chart(cumulative)
    
    # The actual numbers behind the charts
    if st.checkbox("Show the exact yearly counts"):
        yearly_table = yearly_counts.reset_index()
        yearly_table.columns = ['Year', 'Number of Publications']
        st.dataframe(yearly_table)

# Fourth section: Which journals published the most
elif section == "Journal Analysis":
    st.header("Where Was COVID-19 Research Published?")
    
    # Using our cleaned data if available
    if 'df_cleaned' in st.session_state:
        df_cleaned = st.session_state.df_cleaned
    else:
        df_cleaned = df.copy()
    
    # Finding the journals that published the most COVID-19 research
    journal_counts = df_cleaned['journal'].value_counts().head(20)
    
    st.subheader("Top 20 Journals by Number of COVID-19 Papers")
    fig, ax = plt.subplots(figsize=(10, 8))
    journal_counts.sort_values().plot(kind='barh', ax=ax)
    ax.set_xlabel('Number of Publications')
    ax.set_title('Which Journals Published the Most COVID-19 Research?')
    st.pyplot(fig)
    
    # Let users dig into specific journals
    selected_journal = st.selectbox(
        "Pick a journal to learn more about it:",
        options=journal_counts.index.tolist()
    )
    
    if selected_journal:
        journal_data = df_cleaned[df_cleaned['journal'] == selected_journal]
        st.write(f"**{selected_journal}** published {len(journal_data)} papers on COVID-19.")
        
        # Showing some recent papers from this journal
        st.subheader(f"Recent Papers from {selected_journal}")
        
        # Trying to sort by date if we have that information
        if 'publish_time' in journal_data.columns:
            journal_data['year'] = journal_data['publish_time'].apply(
                lambda x: int(re.search(r'(\d{4})', str(x)).group(1)) if pd.notnull(x) and re.search(r'(\d{4})', str(x)) else 0
            )
            recent_papers = journal_data.sort_values('year', ascending=False).head(10)
        else:
            recent_papers = journal_data.head(10)
        
        # Listing out the papers
        for idx, row in recent_papers.iterrows():
            st.write(f"- **{row['title']}** ({(row['year']) if 'year' in row else 'Unknown year'})")

# Fifth section: What words appear most in titles
elif section == "Title Word Analysis":
    st.header("What Words Appear Most in Paper Titles?")
    
    # Using our cleaned data if available
    if 'df_cleaned' in st.session_state:
        df_cleaned = st.session_state.df_cleaned
    else:
        df_cleaned = df.copy()
    
    # Combining all titles into one big text
    all_titles = ' '.join(df_cleaned['title'].dropna().astype(str))
    
    # Cleaning up the text: lowercase, remove punctuation and short words
    words = re.findall(r'\b[a-zA-Z]{3,}\b', all_titles.lower())
    
    # Removing common words that aren't very interesting
    stopwords = set(['the', 'and', 'of', 'in', 'to', 'a', 'for', 'on', 'with', 'by', 'an', 'from', 'at', 'is', 'that', 'as', 'this', 'are', 'be', 'it', 'which', 'has', 'have', 'were', 'was', 'not', 'their', 'its', 'we', 'our', 'can', 'these', 'or', 'using', 'between', 'among', 'during', 'after', 'before'])
    filtered_words = [word for word in words if word not in stopwords]
    
    # Counting how often each word appears
    word_freq = Counter(filtered_words)
    common_words = word_freq.most_common(20)
    
    # Showing the most common words in a table
    st.subheader("Most Common Words in Paper Titles")
    words_df = pd.DataFrame(common_words, columns=['Word', 'Frequency'])
    st.dataframe(words_df)
    
    # Creating a visual word cloud
    st.subheader("Word Cloud of Paper Titles")
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate_from_frequencies(word_freq)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    st.pyplot(fig)
    
    # Let users adjust how common words need to be to appear
    min_freq = st.slider("Only show words that appear at least this many times:", 1, 100, 10)
    filtered_freq = {word: freq for word, freq in word_freq.items() if freq >= min_freq}
    
    st.subheader(f"Words That Appear at Least {min_freq} Times")
    st.write(f"Found {len(filtered_freq)} unique words that meet this criteria.")
    
    # Showing a filtered word cloud based on user selection
    if filtered_freq:
        filtered_wordcloud = WordCloud(width=800, height=400, background_color='white').generate_from_frequencies(filtered_freq)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(filtered_wordcloud, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig)

# Final section: About the project
else:
    st.header("About This Project")
    
    st.write("""
    ## Exploring COVID-19 Research Together
    
    This application helps make sense of the CORD-19 dataset, which contains
    metadata about thousands of COVID-19 and coronavirus-related research papers.
    
    ### What You Can Do Here:
    - **Get to Know the Data**: See what's in the dataset and how it's structured
    - **Clean Up the Data**: Understand how we handle missing information
    - **See Trends Over Time**: Watch how COVID-19 research evolved year by year
    - **Explore Journals**: Discover which publications featured the most COVID-19 research
    - **Analyze Language**: See what words appear most often in paper titles
    
    ### Where the Data Comes From:
    The information comes from the [CORD-19 dataset on Kaggle](https://www.kaggle.com/allen-institute-for-ai/CORD-19-research-challenge),
    a collection of over 400,000 scholarly articles about COVID-19 and related coronaviruses.
    
    ### How This Was Built:
    This application uses:
    - Python 3.7+ for the programming
    - Pandas for working with the data
    - Matplotlib and Seaborn for creating visualizations
    - Streamlit for building the interactive web interface
    
    ### What This Project Demonstrates:
    Through building this application, we've practiced:
    - Loading and exploring real-world datasets
    - Cleaning and preparing data for analysis
    - Creating meaningful visualizations
    - Building interactive web applications
    - Presenting data insights in an accessible way
    """)
    
    st.subheader("Reflections on the Process")
    st.write("""
    Working with the CORD-19 dataset presented interesting challenges, especially in dealing with
    missing information and inconsistent date formats. This process really highlighted how important
    data cleaning is before attempting any analysis.
    
    Creating visualizations that tell a clear story required thinking carefully about which charts
    would best communicate different aspects of the data. Building the Streamlit application was
    particularly valuable for learning how to make data exploration accessible to non-technical users.
    
    Overall, this project provided great experience with the complete data science workflow—from
    loading raw data to presenting polished insights.
    """)

# Friendly footer note
st.sidebar.markdown("---")
st.sidebar.info(
    "This application was created for a data analysis assignment. "
    "The CORD-19 dataset is available on Kaggle for anyone to explore."
)