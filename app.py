import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
import sys
import os

# add src folder to path so we can import spotify_client
sys.path.append('src')
from spotify_client import enrich_song, enrich_multiple

# ─────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Spotify Song Recommender",
    page_icon="🎵",
    layout="wide"
)

# ─────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("data/tracks_cleaned.csv")
    return df

df = load_data()

# ─────────────────────────────────────────
# FEATURES AND WEIGHTS
# ─────────────────────────────────────────
FEATURES = [
    'danceability', 'energy', 'valence', 'tempo',
    'acousticness', 'instrumentalness', 'liveness',
    'speechiness', 'loudness'
]

# energy and valence weighted higher — they matter most for music taste
WEIGHTS = np.array([1.2, 1.5, 1.5, 1.0, 1.0, 0.8, 0.7, 0.7, 1.0])

# ─────────────────────────────────────────
# RECOMMENDER FUNCTION
# ─────────────────────────────────────────
def recommend(song_name, n=10):
    matches = df[df['track_name'].str.lower() == song_name.strip().lower()]

    if matches.empty:
        return None, None, song_name

    # pick most popular version
    song = matches.loc[matches['popularity'].idxmax()]
    song_genre = song['track_genre']

    # filter to same genre
    genre_df = df[df['track_genre'] == song_genre].copy()
    genre_df = genre_df.reset_index(drop=True)

    # scale and apply weights
    scaler = MinMaxScaler()
    genre_scaled = scaler.fit_transform(genre_df[FEATURES])
    genre_weighted = genre_scaled * WEIGHTS

    # find song index
    song_idx = genre_df[
        (genre_df['track_name'].str.lower() == song_name.strip().lower()) &
        (genre_df['artists'] == song['artists'])
    ].index[0]

    # compute similarity
    song_vector = genre_weighted[song_idx].reshape(1, -1)
    scores = cosine_similarity(song_vector, genre_weighted)[0]

    # sort and get top n
    sorted_indices = np.argsort(scores)[::-1]
    top_indices = [i for i in sorted_indices if i != song_idx][:n]

    results = genre_df.iloc[top_indices][
        ['track_name', 'artists', 'track_genre',
         'danceability', 'energy', 'valence', 'popularity']
    ].copy()
    results['similarity'] = [round(scores[i], 3) for i in top_indices]
    results = results.reset_index(drop=True)

    return results, song, None


def recommend_by_mood(mood, n=10):
    mood_map = {
        "😊 Happy":     {"valence": (0.7, 1.0), "energy": (0.5, 0.8)},
        "😢 Sad":       {"valence": (0.0, 0.3), "energy": (0.0, 0.4)},
        "⚡ Energetic": {"valence": (0.5, 1.0), "energy": (0.8, 1.0)},
        "😌 Chill":     {"valence": (0.4, 0.7), "energy": (0.0, 0.35)},
        "🎯 Focus":     {"valence": (0.2, 0.5), "energy": (0.25, 0.5)},
        "💪 Workout":   {"valence": (0.6, 1.0), "energy": (0.85, 1.0)},
    }

    ranges = mood_map[mood]
    v_min, v_max = ranges["valence"]
    e_min, e_max = ranges["energy"]

    filtered = df[
        (df['valence']    >= v_min) & (df['valence']    <= v_max) &
        (df['energy']     >= e_min) & (df['energy']     <= e_max) &
        (df['popularity'] >= 30)
    ].copy()

    results = filtered.sample(n=min(n, len(filtered)), random_state=None)
    results = results[['track_name', 'artists', 'track_genre',
                        'valence', 'energy', 'danceability', 'popularity']]
    results = results.reset_index(drop=True)
    return results, len(filtered)


def display_song_card(track_name, artists, spotify_url, album_image, extra_info=""):
    """
    Displays a song as a visual card with album art and spotify link.
    """
    col_img, col_info = st.columns([1, 4])
    with col_img:
        if album_image:
            st.image(album_image, width=80)
        else:
            st.write("🎵")
    with col_info:
        if spotify_url:
            st.markdown(f"**[{track_name}]({spotify_url})**")
        else:
            st.markdown(f"**{track_name}**")
        st.caption(f"{artists} {extra_info}")


# ─────────────────────────────────────────
# UI
# ─────────────────────────────────────────
st.title("🎵 Spotify Song Recommender")
st.markdown("Find songs similar to what you love, or discover music by mood.")
st.markdown("---")

tab1, tab2 = st.tabs(["🔍 Search by Song", "🎭 Search by Mood"])

# ── TAB 1: Song Search ──
with tab1:
    st.subheader("Enter a song you like")

    col_input, col_slider = st.columns([3, 1])
    with col_input:
        song_input = st.text_input(
            label="Song name",
            placeholder="e.g. Come As You Are, Levitating, Rockstar...",
            label_visibility="collapsed"
        )
    with col_slider:
        n_results = st.slider("Results", 5, 20, 10)

    if st.button("🎵 Get Recommendations", type="primary"):
        if song_input.strip() == "":
            st.warning("Please enter a song name first.")
        else:
            with st.spinner("Finding similar songs..."):
                results, input_song, _ = recommend(song_input, n=n_results)

            if results is None:
                st.error(f"'{song_input}' not found in dataset.")
                close = df[df['track_name'].str.lower().str.contains(
                    song_input.strip().lower(), na=False
                )][['track_name', 'artists', 'track_genre']].head(5)
                if not close.empty:
                    st.markdown("**Did you mean:**")
                    st.dataframe(close, use_container_width=True)
            else:
                # enrich the input song with Spotify data
                input_enriched = enrich_song(
                    input_song['track_name'],
                    input_song['artists']
                )

                # show the input song info
                st.markdown("### You searched for:")
                if input_enriched:
                    display_song_card(
                        input_enriched['track_name'],
                        input_enriched['artists'],
                        input_enriched['spotify_url'],
                        input_enriched['album_image'],
                        f"• {input_song['track_genre']} • Popularity: {input_song['popularity']}"
                    )
                st.markdown("---")
                st.markdown(f"### Top {n_results} Similar Songs")

                # enrich recommendations with Spotify data
                # convert results to list of dicts for enrichment
                songs_list = results[['track_name', 'artists']].to_dict('records')

                with st.spinner("Fetching album art..."):
                    enriched = enrich_multiple(songs_list)

                # display as cards
                for i, (song, enriched_song) in enumerate(
                    zip(results.itertuples(), enriched), 1
                ):
                    with st.container():
                        col_num, col_card, col_stats = st.columns([0.3, 3, 3])

                        with col_num:
                            st.markdown(f"### {i}")

                        with col_card:
                            display_song_card(
                                song.track_name,
                                song.artists,
                                enriched_song.get('spotify_url'),
                                enriched_song.get('album_image'),
                                f"• {song.track_genre}"
                            )

                        with col_stats:
                            # mini progress bars for audio features
                            st.progress(song.energy,
                                text=f"Energy {int(song.energy*100)}%")
                            st.progress(song.valence,
                                text=f"Happiness {int(song.valence*100)}%")
                            st.progress(float(song.similarity),
                                text=f"Match {int(song.similarity*100)}%")
                    st.divider()

# ── TAB 2: Mood Search ──
with tab2:
    st.subheader("What's your mood right now?")

    col1, col2, col3 = st.columns(3)
    with col1:
        mood1 = st.button("😊 Happy",     use_container_width=True)
        mood2 = st.button("😢 Sad",       use_container_width=True)
    with col2:
        mood3 = st.button("⚡ Energetic", use_container_width=True)
        mood4 = st.button("😌 Chill",     use_container_width=True)
    with col3:
        mood5 = st.button("🎯 Focus",     use_container_width=True)
        mood6 = st.button("💪 Workout",   use_container_width=True)

    selected_mood = None
    if mood1: selected_mood = "😊 Happy"
    if mood2: selected_mood = "😢 Sad"
    if mood3: selected_mood = "⚡ Energetic"
    if mood4: selected_mood = "😌 Chill"
    if mood5: selected_mood = "🎯 Focus"
    if mood6: selected_mood = "💪 Workout"

    if selected_mood:
        with st.spinner(f"Finding {selected_mood} songs..."):
            mood_results, total = recommend_by_mood(selected_mood, n=10)

        st.success(f"Found {total} songs matching **{selected_mood}**. Showing 10 random ones.")
        st.markdown("*Click the mood button again for different songs!*")

        # enrich mood results with album art
        songs_list = mood_results[['track_name', 'artists']].to_dict('records')
        with st.spinner("Fetching album art..."):
            enriched = enrich_multiple(songs_list)

        for i, (song, enriched_song) in enumerate(
            zip(mood_results.itertuples(), enriched), 1
        ):
            with st.container():
                col_num, col_card, col_stats = st.columns([0.3, 3, 3])

                with col_num:
                    st.markdown(f"### {i}")

                with col_card:
                    display_song_card(
                        song.track_name,
                        song.artists,
                        enriched_song.get('spotify_url'),
                        enriched_song.get('album_image'),
                        f"• {song.track_genre}"
                    )

                with col_stats:
                    st.progress(float(song.energy),
                        text=f"Energy {int(song.energy*100)}%")
                    st.progress(float(song.valence),
                        text=f"Happiness {int(song.valence*100)}%")
                    st.progress(min(float(song.popularity)/100, 1.0),
                        text=f"Popularity {int(song.popularity)}%")
            st.divider()

# ── FOOTER ──
st.markdown("---")
st.markdown("Built with Scikit-learn + Streamlit + Spotify API")