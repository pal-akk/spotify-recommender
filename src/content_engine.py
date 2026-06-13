import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
df = pd.read_csv("C:/Users/chpal/spotify-recommender/data/tracks_cleaned.csv")
print(f"Dataset loaded: {df.shape[0]} songs, {df['track_genre'].nunique()} genres")

FEATURES = [
    'danceability', 'energy', 'valence', 'tempo',
    'acousticness', 'instrumentalness', 'liveness',
    'speechiness', 'loudness'
]
def recommend(song_name, n=10):
    """
    Given a song name, returns n most similar songs from the same genre.

    Arguments:
        song_name : str  — name of the song you want recommendations for
        n         : int  — how many recommendations to return (default 10)
    
    Returns:
        pandas DataFrame with recommended songs and their similarity scores
    """
    matches = df[df['track_name'].str.lower() == song_name.strip().lower()]

    # if song not found, show close matches to help the user
    if matches.empty:
        print(f"\n'{song_name}' not found in dataset.")
        print("Did you mean one of these?")
        close = df[df['track_name'].str.lower().str.contains(
            song_name.strip().lower(), na=False
        )]
        if close.empty:
            print("No close matches found either. Try a different song name.")
        else:
            print(close[['track_name', 'artists', 'track_genre']].head(5).to_string())
        return None
    if len(matches) > 1:
        print(f"\nMultiple songs found with name '{song_name}':")
        print(matches[['track_name', 'artists', 'track_genre']].to_string())
        print("\nUsing the first result. To pick a specific one,")
        print("use recommend_by_artist() function below.")

    # take the most popular version instead of just the first one
    song = matches.loc[matches['popularity'].idxmax()]
    song_genre = song['track_genre']

    print(f"\nFound  : '{song['track_name']}' by {song['artists']}")
    print(f"Genre  : {song_genre}")
    # ── 3b. Filter dataset to same genre ──
    genre_df = df[df['track_genre'] == song_genre].copy()
    genre_df = genre_df.reset_index(drop=True)
    print(f"Pool   : {len(genre_df)} songs in '{song_genre}' to compare against")
    # ── 3c. Scale features within this genre ──
    # MinMaxScaler converts every feature to 0-1 range
    # so loudness (-60 to 0) and tempo (0-250) don't unfairly
    # dominate the similarity score over 0-1 features
    scaler = MinMaxScaler()
    genre_scaled = scaler.fit_transform(genre_df[FEATURES])
     # genre_scaled is now a 2D numpy array
    # shape: (number of songs in genre, 9 features)

    # ── 3d. Find the song's position in the filtered dataframe ──
    song_idx = genre_df[
        genre_df['track_name'].str.lower() == song_name.strip().lower()
    ].index[0]
     # ── 3e. Compute cosine similarity ──
    song_vector = genre_scaled[song_idx].reshape(1, -1)
    scores = cosine_similarity(song_vector, genre_scaled)[0]
    sorted_indices = np.argsort(scores)[::-1]
    # remove the song itself from results (it always scores 1.0 with itself)
    top_indices = [i for i in sorted_indices if i != song_idx][:n]

    # ── 3g. Build a clean results table ──
    results = genre_df.iloc[top_indices][
        ['track_name', 'artists', 'track_genre',
         'danceability', 'energy', 'valence', 'tempo', 'loudness']
    ].copy()

    # add similarity score column
    results['similarity'] = [round(scores[i], 3) for i in top_indices]
    results = results.reset_index(drop=True)
    results.index += 1  # number rows from 1 not 0 — cleaner to read

    return results
# ─────────────────────────────────────────
# BONUS — recommend by artist name too
# ─────────────────────────────────────────

def recommend_by_artist(song_name, artist_name, n=10):
    """
    Same as recommend() but you also specify the artist.
    Useful when multiple songs share the same name.

    Example: recommend_by_artist("Rockstar", "Post Malone")
    """
    matches = df[
        (df['track_name'].str.lower() == song_name.strip().lower()) &
        (df['artists'].str.lower().str.contains(artist_name.strip().lower()))
    ]

    if matches.empty:
        print(f"No song called '{song_name}' by '{artist_name}' found.")
        return None

    # temporarily rename the match so recommend() can find it cleanly
    # we just reuse the same logic
    song = matches.iloc[0]
    print(f"Found: '{song['track_name']}' by {song['artists']}")
    return recommend(song['track_name'], n=n)


# ─────────────────────────────────────────
# STEP 4 — Test it
# ─────────────────────────────────────────
# this block only runs when you run this file directly
# it is skipped when another file imports this file

# ─────────────────────────────────────────
# STEP 4 — Test it
# ─────────────────────────────────────────

print("=" * 50)
print("TEST 1 — standard recommendation")
print("=" * 50)
result = recommend("Come As You Are")
if result is not None:
    print("\nTop 10 Recommendations:")
    print(result.to_string())

print("\n" + "=" * 50)
print("TEST 2 — song not in dataset")
print("=" * 50)
recommend("blinding lights")

print("\n" + "=" * 50)
print("TEST 3 — recommend by artist")
print("=" * 50)
result2 = recommend_by_artist("Rockstar", "Post Malone")
if result2 is not None:
    print("\nTop 10 Recommendations:")
    print(result2.to_string())
# check how Post Malone is stored in dataset
print(df[df['artists'].str.lower().str.contains('post malone')][['track_name','artists']].head(10))


