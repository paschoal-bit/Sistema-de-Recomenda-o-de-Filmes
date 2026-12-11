import html
import pandas as pd
import streamlit as st

from src.tmdb_api import search_movie_poster


def render_movie_card(movie):
    """Exibe um cartão padronizado com informações de um filme."""

    title = movie.get("title", "Título desconhecido")
    genres = movie.get("genres", "Gênero não informado")
    rating = movie.get("rating")
    hybrid_score = movie.get("hybrid_score")
    poster_path = movie.get("poster_path")

    # Busca o pôster na API caso não exista no dataset
    if not isinstance(poster_path, str) or not poster_path.strip():
        try:
            poster_path = search_movie_poster(title)
        except Exception:
            poster_path = None

    # Prepara a URL do pôster
    if poster_path:
        poster_path = poster_path.strip()

        if not poster_path.startswith("/"):
            poster_path = "/" + poster_path

        poster_url = f"https://image.tmdb.org/t/p/w500{poster_path}"
        poster_html = f'<img src="{poster_url}" alt="Pôster de {html.escape(str(title))}">'
    else:
        poster_html = '<div class="poster-placeholder">Pôster indisponível</div>'

    # Prepara os textos
    title = html.escape(str(title))
    genres = html.escape(str(genres))

    if pd.notna(rating):
        rating_html = f"<strong>★ {float(rating):.1f}/10</strong>"
    else:
        rating_html = "<span>Avaliação indisponível</span>"

    if hybrid_score is not None and pd.notna(hybrid_score):
        score_html = (
            f'<div class="hybrid-score">'
            f'Pontuação híbrida: {float(hybrid_score):.3f}'
            f'</div>'
        )
    else:
        score_html = ""

    card_html = f"""
    <style>
        .movie-card {{
            height: 465px;
            box-sizing: border-box;
            display: flex;
            flex-direction: column;
            padding: 15px;
            margin-bottom: 18px;
            background-color: #0c1017;
            border: 1px solid #343b49;
            border-radius: 10px;
            color: #f5f5f5;
        }}

        .movie-poster {{
            height: 205px;
            min-height: 205px;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 14px;
            overflow: hidden;
            background-color: #080b10;
            border-radius: 7px;
        }}

        .movie-poster img {{
            width: 100%;
            height: 100%;
            object-fit: contain;
        }}

        .poster-placeholder {{
            color: #9299a6;
            font-size: 13px;
        }}

        .movie-title {{
            min-height: 55px;
            max-height: 55px;
            overflow: hidden;
            font-size: 19px;
            font-weight: 700;
            line-height: 1.35;
            color: #ffffff;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
        }}

        .movie-genres {{
            height: 55px;
            overflow: hidden;
            margin-top: 8px;
            color: #9299a6;
            font-size: 13px;
            line-height: 1.5;
            display: -webkit-box;
            -webkit-line-clamp: 3;
            -webkit-box-orient: vertical;
        }}

        .movie-rating {{
            margin-top: auto;
            padding-top: 10px;
            color: #ffffff;
            font-size: 14px;
        }}

        .movie-rating strong {{
            color: #ffffff;
        }}

        .hybrid-score {{
            margin-top: 7px;
            color: #9299a6;
            font-size: 12px;
        }}
    </style>

    <div class="movie-card">
        <div class="movie-poster">
            {poster_html}
        </div>

        <div class="movie-title">{title}</div>

        <div class="movie-genres">{genres}</div>

        <div class="movie-rating">
            {rating_html}
            {score_html}
        </div>
    </div>
    """

    st.html(card_html)