import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import plotly.express as px

# Page Configuration
st.set_page_config(page_title="Movie Recommendation Dashboard", page_icon="🎬", layout="wide")

# ----------------------------------------------
# 1. Load Data from User Upload
# ----------------------------------------------
@st.cache_data
def load_movies(movies_file):
    df = pd.read_csv(movies_file)
    df['year'] = df['title'].str.extract(r'\((\d{4})\)').astype(float)
    df['genre_list'] = df['genres'].str.split('|')
    return df

@st.cache_data
def load_ratings(ratings_file):
    df = pd.read_csv(ratings_file)
    return df

# ----------------------------------------------
# 2. Recommendation System
# ----------------------------------------------
def get_content_recommendations(movies_df, user_ratings, n_recommendations=5):
    if not user_ratings:
        return movies_df.head(n_recommendations)
    
    tfidf = TfidfVectorizer(token_pattern=r'[^|]+')
    tfidf_matrix = tfidf.fit_transform(movies_df['genres'])
    similarity_matrix = cosine_similarity(tfidf_matrix)
    
    user_profile = np.zeros(len(movies_df))
    rated_indices = []

    for movie_id, rating in user_ratings.items():
        if movie_id in movies_df['movieId'].values:
            idx = movies_df[movies_df['movieId'] == movie_id].index[0]
            rated_indices.append(idx)
            weight = (rating - 1) / 4
            user_profile += weight * similarity_matrix[idx]

    if rated_indices:
        user_profile = user_profile / len(rated_indices)
        for idx in rated_indices:
            user_profile[idx] = 0

    top_indices = np.argsort(user_profile)[::-1][:n_recommendations]
    recommendations = movies_df.iloc[top_indices].copy()
    recommendations['similarity_score'] = user_profile[top_indices]
    return recommendations

# ----------------------------------------------
# 3. Streamlit App
# ----------------------------------------------
if 'user_ratings' not in st.session_state:
    st.session_state.user_ratings = {}

st.title("🎬 Movie Recommendation Dashboard")
st.markdown("Upload the **movies.csv** and **ratings.csv** files from the MovieLens Small Dataset to start.")

# Upload files
movies_file = st.file_uploader("Upload movies.csv", type=['csv'])
ratings_file = st.file_uploader("Upload ratings.csv", type=['csv'])

if movies_file and ratings_file:
    movies_df = load_movies(movies_file)
    ratings_df = load_ratings(ratings_file)

    st.write(f"Loaded {len(movies_df)} movies and {len(ratings_df)} ratings.")

    page = st.sidebar.selectbox("Navigate to:", ["Movie Explorer", "Recommendations", "Analytics"])

    # ----------------------------------------------
    # Movie Explorer
    # ----------------------------------------------
    if page == "Movie Explorer":
        st.header("🔍 Movie Explorer")
        search_term = st.text_input("Search movies by title:")
        filtered_movies = movies_df[movies_df['title'].str.contains(search_term, case=False)] if search_term else movies_df

        st.subheader(f"Found {len(filtered_movies)} movies")
        for idx, movie in filtered_movies.iterrows():
            col1, col2, col3 = st.columns([3, 1, 1])
            with col1:
                st.write(f"**{movie['title']}**")
                st.write(f"Genres: {movie['genres']}")
            with col2:
                current_rating = st.session_state.user_ratings.get(movie['movieId'], 0)
                user_rating = st.selectbox("Your Rating:", [0, 1, 2, 3, 4, 5], index=current_rating, key=f"rating_{movie['movieId']}")
                if user_rating > 0:
                    st.session_state.user_ratings[movie['movieId']] = user_rating
                elif movie['movieId'] in st.session_state.user_ratings:
                    del st.session_state.user_ratings[movie['movieId']]
            with col3:
                if st.button("👍 Like", key=f"like_{movie['movieId']}"):
                    st.session_state.user_ratings[movie['movieId']] = 5
                    st.experimental_rerun()
            st.markdown("---")

    # ----------------------------------------------
    # Recommendations
    # ----------------------------------------------
    elif page == "Recommendations":
        st.header("🎯 Movie Recommendations")
        if not st.session_state.user_ratings:
            st.info("Rate some movies in the Explorer tab to get personalized recommendations.")
        else:
            st.success(f"You have rated {len(st.session_state.user_ratings)} movies")
            num_recs = st.slider("Number of recommendations:", 3, 10, 5)
            if st.button("Generate Recommendations", type="primary"):
                recommendations = get_content_recommendations(movies_df, st.session_state.user_ratings, num_recs)
                st.subheader("Recommended Movies:")
                for i, (idx, movie) in enumerate(recommendations.iterrows(), 1):
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.write(f"**{i}. {movie['title']}**")
                        st.write(f"Genres: {movie['genres']}")
                        st.write(f"Match Score: {movie['similarity_score']:.2f}")
                    with col2:
                        if st.button("Add to Favorites", key=f"fav_{movie['movieId']}"):
                            st.session_state.user_ratings[movie['movieId']] = 5
                            st.success("Added to favorites!")
                    st.markdown("---")

    # ----------------------------------------------
    # Analytics
    # ----------------------------------------------
    elif page == "Analytics":
        st.header("📈 Movie Analytics")

        st.subheader("Genre Distribution")
        all_genres = sum(movies_df['genre_list'], [])
        genre_counts = pd.Series(all_genres).value_counts()
        fig1 = px.bar(x=genre_counts.values, y=genre_counts.index, orientation='h',
                      title="Genre Frequency", labels={'x': 'Number of Movies', 'y': 'Genre'})
        st.plotly_chart(fig1, use_container_width=True)

        st.subheader("Movie Ratings Distribution")
        fig2 = px.histogram(ratings_df, x='rating', nbins=10, title="Ratings Histogram")
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Movies by Release Year")
        year_df = movies_df.dropna(subset=['year'])
        fig3 = px.histogram(year_df, x='year', nbins=20, title="Release Year Distribution")
        st.plotly_chart(fig3, use_container_width=True)

        st.subheader("Average Rating by Genre")
        genre_avg = {}
        for genre in genre_counts.index:
            genre_movies = movies_df[movies_df['genres'].str.contains(genre)]
            movie_ids = genre_movies['movieId'].values
            genre_ratings = ratings_df[ratings_df['movieId'].isin(movie_ids)]
            if not genre_ratings.empty:
                genre_avg[genre] = genre_ratings['rating'].mean()
        genre_avg_df = pd.DataFrame.from_dict(genre_avg, orient='index', columns=['Average Rating']).sort_values(by='Average Rating', ascending=False)
        fig4 = px.bar(genre_avg_df, x='Average Rating', y=genre_avg_df.index, orientation='h', title="Average Rating per Genre")
        st.plotly_chart(fig4, use_container_width=True)

        st.subheader("Box Plot: Rating Distribution by Genre")
        genre_ratings_data = []
        for genre in genre_counts.index[:10]:
            genre_movies = movies_df[movies_df['genres'].str.contains(genre)]
            genre_ratings = ratings_df[ratings_df['movieId'].isin(genre_movies['movieId'])].copy()
            if not genre_ratings.empty:
                genre_ratings['Genre'] = genre
                genre_ratings_data.append(genre_ratings)
        if genre_ratings_data:
            genre_ratings_combined = pd.concat(genre_ratings_data)
            fig5 = px.box(genre_ratings_combined, x='Genre', y='rating', title="Rating Distribution by Genre")
            st.plotly_chart(fig5, use_container_width=True)

        st.subheader("Scatter Plot: Avg Rating vs Number of Ratings per Movie")
        movie_stats = ratings_df.groupby('movieId').agg({'rating': ['mean', 'count']})
        movie_stats.columns = ['avg_rating', 'num_ratings']
        movie_stats = movie_stats.reset_index()
        merged_df = pd.merge(movie_stats, movies_df[['movieId', 'title']], on='movieId')
        fig6 = px.scatter(merged_df, x='num_ratings', y='avg_rating', hover_name='title',
                          title="Average Rating vs Number of Ratings",
                          labels={'num_ratings': 'Number of Ratings', 'avg_rating': 'Average Rating'})
        st.plotly_chart(fig6, use_container_width=True)

        st.subheader("Top Rated Movies (min 50 ratings)")
        top_movies = merged_df[merged_df['num_ratings'] >= 50].sort_values(by='avg_rating', ascending=False).head(10)
        fig7 = px.bar(top_movies, x='avg_rating', y='title', orientation='h',
                      title="Top Rated Movies (Min 50 Ratings)", labels={'avg_rating': 'Average Rating', 'title': 'Movie Title'})
        st.plotly_chart(fig7, use_container_width=True)

        if st.session_state.user_ratings:
            st.subheader("Your Movie Ratings")
            titles = []
            scores = []
            for movie_id, rating in st.session_state.user_ratings.items():
                movie = movies_df[movies_df['movieId'] == movie_id]
                if not movie.empty:
                    titles.append(movie.iloc[0]['title'])
                    scores.append(rating)
            fig8 = px.bar(x=scores, y=titles, orientation='h', title="Your Rated Movies",
                          labels={'x': 'Rating', 'y': 'Movies'})
            st.plotly_chart(fig8, use_container_width=True)

        st.subheader("📊 Correlation Heatmap: Movie Stats")
        stats_corr = movie_stats[['avg_rating', 'num_ratings']].corr()
        fig_corr = px.imshow(stats_corr, text_auto=True, color_continuous_scale='RdBu_r', 
                             title="Correlation Between Average Rating and Number of Ratings")
        st.plotly_chart(fig_corr, use_container_width=True)

        st.subheader("📅 Timeline Trend: Movies Released per Decade")
        year_df['decade'] = (year_df['year'] // 10) * 10
        decade_counts = year_df['decade'].value_counts().sort_index()
        fig_timeline = px.bar(x=decade_counts.index.astype(int), y=decade_counts.values,
                              labels={'x': 'Decade', 'y': 'Number of Movies'},
                              title="Number of Movies Released per Decade")
        st.plotly_chart(fig_timeline, use_container_width=True)

        st.subheader("📈 Average Rating Over Time")
        ratings_with_year = pd.merge(ratings_df, movies_df[['movieId', 'year']], on='movieId').dropna(subset=['year'])
        yearly_avg = ratings_with_year.groupby(ratings_with_year['year'].astype(int)).agg({'rating': 'mean'}).reset_index()
        fig_avg_time = px.line(yearly_avg, x='year', y='rating', title="Average Movie Rating Over Years",
                               labels={'year': 'Year', 'rating': 'Average Rating'})
        st.plotly_chart(fig_avg_time, use_container_width=True)
