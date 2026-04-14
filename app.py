import os
import pickle
import pandas as pd
import requests
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple

# Configuration & Constants
TMDB_API_URL = "https://api.themoviedb.org/3/movie/{}"
TMDB_IMAGE_URL = "https://image.tmdb.org/t/p/w500"
PLACEHOLDER_IMAGE = "https://via.placeholder.com/500x750?text=Poster+Not+Found"

# Page Settings
st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

@st.cache_data
def load_resources() -> Tuple[pd.DataFrame, list]:
    try:
        with open('movie_dict.pkl', 'rb') as f:
            movies = pd.DataFrame(pickle.load(f))
        with open('embeddings.pkl', 'rb') as f:
            embeddings = pickle.load(f)
        return movies, embeddings
    except FileNotFoundError as e:
        st.error(f"Missing resource file: {e}")
        st.stop()

def fetch_poster(movie_name: str) -> str:
    api_key = st.secrets.get("TMDB_API_KEY")
    
    print("Movie:", movie_name)  # DEBUG
    
    if not api_key:
        print("No API key")
        return PLACEHOLDER_IMAGE
    
    try:
        response = requests.get(
            "https://api.themoviedb.org/3/search/movie",
            params={"api_key": api_key, "query": movie_name},
            timeout=5
        )
        
        print("Status:", response.status_code)  # DEBUG
        
        data = response.json()
        print("Response:", data)  # DEBUG
        
        results = data.get("results")
        
        if results and len(results) > 0:
            poster_path = results[0].get("poster_path")
            print("Poster path:", poster_path)  # DEBUG
            
            if poster_path:
                return "https://image.tmdb.org/t/p/w500" + poster_path
        
        return PLACEHOLDER_IMAGE
    
    except Exception as e:
        print("Error:", e)
        return PLACEHOLDER_IMAGE

def get_recommendations(
    movie_title: str, 
    movies: pd.DataFrame, 
    embeddings: list
) -> Tuple[List[str], List[str]]:
    
    idx = movies[movies['title'] == movie_title].index[0]
    target_vec = embeddings[idx].reshape(1, -1)
    
    scores = cosine_similarity(target_vec, embeddings)[0]
    top_indices = sorted(list(enumerate(scores)), key=lambda x: x[1], reverse=True)[1:6]

    results = []
    posters = []
    
    for i, _ in top_indices:
        movie_row = movies.iloc[i]
        results.append(movie_row['title'])
        posters.append(fetch_poster(movie_row['title']))
        
    return results, posters

def main():
    st.title("🎬 Semantic Movie Recommender")
    
    movies, embeddings = load_resources()

    selected = st.selectbox(
        "Select a movie to find similar titles:", 
        options=movies['title'].values, 
        index=None
    )

    if st.button("Recommend", type="primary") and selected:
        with st.spinner("Analyzing semantic relationships..."):
            names, posters = get_recommendations(selected, movies, embeddings)
            
            cols = st.columns(len(names))
            for col, name, poster in zip(cols, names, posters):
                with col:
                    st.image(poster, use_container_width=True)
                    st.markdown(f"**{name}**")

if __name__ == "__main__":
    main()