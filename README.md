🎬 Movie Recommender System

A semantic movie recommendation web app built using Streamlit and Sentence Transformers.
It suggests similar movies based on the meaning of movie descriptions (overview) instead of just keywords.

🚀 Features
🔍 Select a movie and get similar recommendations
🧠 Uses semantic similarity (NLP embeddings)
🎥 Fetches movie posters using TMDb API
⚡ Fast recommendations using precomputed embeddings
🌐 Simple and interactive UI with Streamlit
🛠️ Tech Stack
Python
Streamlit
Pandas
Scikit-learn
Sentence-Transformers
TMDb API

📁 Project Structure
movie_recommend/
│
├── app.py                # Streamlit app
├── train.py              # Script to generate embeddings
├── movies.csv            # Dataset
├── embeddings.pkl        # Saved embeddings
├── movie_dict.pkl        # Processed movie data
├── requirements.txt      # Dependencies
└── .streamlit/
    └── secrets.toml      # API key (not uploaded)
    
⚙️ Installation & Setup
1️⃣ Clone the repository
git clone https://github.com/your-username/movie-recommender.git
cd movie-recommender
2️⃣ Create virtual environment
python -m venv venv
venv\Scripts\activate
3️⃣ Install dependencies
pip install -r requirements.txt
4️⃣ Add TMDb API Key
Create a file: .streamlit/secrets.toml
Add: TMDB_API_KEY = "your_api_key_here"
Get API key from TMDb
5️⃣ Run the app
streamlit run app.py

🧠 How It Works
1. Movie descriptions are converted into vector embeddings using a transformer model
2. Cosine similarity is used to find similar movies
3. Top 5 similar movies are displayed
4. Posters are fetched dynamically using TMDb API
