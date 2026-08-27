from .helper import storage_p

playlist_url = "https://www.youtube.com/playlist?list=PLMdm5LHKvQJE"

cache_dir = storage_p("cache")
songs_dir = storage_p("songs")
saved_models = storage_p("saved_models")


embedding_weight: float = 0.7
tag_weights: float = 0.3
sample_rate: int = 16000
