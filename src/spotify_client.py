import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
from dotenv import load_dotenv
import os

load_dotenv()

client_id     = os.getenv("SPOTIFY_CLIENT_ID")
client_secret = os.getenv("SPOTIFY_CLIENT_SECRET")

auth_manager = SpotifyClientCredentials(
    client_id=client_id,
    client_secret=client_secret
)
sp = spotipy.Spotify(auth_manager=auth_manager)


def enrich_song(song_name, artist_name=""):
    """
    Search Spotify for a song and return visual enrichment data.
    — album art URL (to display in the app)
    — clickable Spotify link
    — artist and album name
    
    We don't need audio features from Spotify —
    we already have them in our Kaggle dataset.
    """
    query = f"{song_name} {artist_name}".strip()
    
    try:
        results = sp.search(q=query, limit=5, type='track')
        tracks  = results['tracks']['items']

        if not tracks:
            return None

        track = tracks[0]

        return {
            'track_name':  track['name'],
            'artists':     ', '.join([a['name'] for a in track['artists']]),
            'album':       track['album']['name'],
            'spotify_url': track['external_urls']['spotify'],
            'album_image': track['album']['images'][0]['url'] if track['album']['images'] else None,
            'preview_url': track.get('preview_url', None),
        }
    except Exception as e:
        print(f"Spotify search error: {e}")
        return None


def enrich_multiple(songs):
    """
    Enrich a list of songs with Spotify data.
    
    Arguments:
        songs : list of dicts, each with 'track_name' and 'artists' keys
    
    Returns:
        list of dicts with added spotify_url and album_image
    """
    enriched = []
    for song in songs:
        info = enrich_song(song['track_name'], song['artists'])
        if info:
            song['spotify_url']  = info['spotify_url']
            song['album_image']  = info['album_image']
            song['preview_url']  = info['preview_url']
        else:
            song['spotify_url']  = None
            song['album_image']  = None
            song['preview_url']  = None
        enriched.append(song)
    return enriched


# ─────────────────────────────────────────
# TEST
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("Testing Spotify enrichment...\n")

    result = enrich_song("Blinding Lights", "The Weeknd")

    if result:
        print(f"Song       : {result['track_name']}")
        print(f"Artist     : {result['artists']}")
        print(f"Album      : {result['album']}")
        print(f"Spotify    : {result['spotify_url']}")
        print(f"Album Art  : {result['album_image']}")
        print(f"Preview    : {result['preview_url']}")
        print("\n✅ Spotify connection working perfectly!")
    else:
        print("❌ Something went wrong.")