from yt_dlp import YoutubeDL
import yt_dlp
from pathlib import Path


def get_playlist_videos(playlist_url):
    opts = {
        "extract_flat": True,
        "quiet": True,
        "skip_download": True,
    }

    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(playlist_url, download=False)

    video_links = []

    for entry in info.get("entries", []):
        if entry and entry.get("id"):
            video_links.append(f"https://www.youtube.com/watch?v={entry['id']}")

    return video_links


def video_info(link):
    """Gets all the video information from YouTube given the link using yt-dlp."""
    options = {
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        return ydl.extract_info(link, download=False)


def load_music(link, file_path):
    options = {
        "format": "bestaudio/best",
        "outtmpl": file_path,
        "quiet": False,
        "no_warnings": False,
        "extractor_args": {"youtube": {"player_client": ["mweb"]}},
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "320",
            }
        ],
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(link, download=True)
        output_path = ydl.prepare_filename(info).rsplit(".", 1)[0] + ".mp3"

    return str(Path(output_path).resolve())


if __name__ == "__main__":
    load_music("https://www.youtube.com/watch?v=-1A-ul0uWPo", "something")
