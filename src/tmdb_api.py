
import os
from functools import lru_cache
from pathlib import Path

import requests
from dotenv import load_dotenv


# Localiza o arquivo .env na raiz do projeto
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

TMDB_ACCESS_TOKEN = os.getenv("TMDB_ACCESS_TOKEN")

TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"


@lru_cache(maxsize=512)
def search_movie_poster(movie_title):
    """Busca o caminho do pôster de um filme no TMDB."""

    if not TMDB_ACCESS_TOKEN:
        raise ValueError("Token de acesso do TMDB não encontrado.")

    if not movie_title or not movie_title.strip():
        return None

    headers = {
        "Authorization": f"Bearer {TMDB_ACCESS_TOKEN}",
        "accept": "application/json",
    }

    params = {
        "query": movie_title.strip(),
        "language": "pt-BR",
        "include_adult": False,
    }

    response = requests.get(
        TMDB_SEARCH_URL,
        headers=headers,
        params=params,
        timeout=10,
    )

    response.raise_for_status()

    results = response.json().get("results", [])

    for movie in results:
        poster_path = movie.get("poster_path")

        if poster_path:
            return poster_path

    return None