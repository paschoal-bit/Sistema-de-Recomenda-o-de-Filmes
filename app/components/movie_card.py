
import pandas as pd
import streamlit as st


def render_movie_card(movie):
    """Exibe um cartão com informações de um filme."""

    title = movie.get("title", "Título desconhecido")
    genres = movie.get("genres", "Gênero não informado")
    rating = movie.get("rating")
    poster_path = movie.get("poster_path")

    with st.container(border=True):

        # Pôster real do TMDB
        poster_path = movie.get("poster_path")

        if isinstance(poster_path, str) and poster_path.strip():
            poster_path = poster_path.strip()

            if not poster_path.startswith("/"):
                poster_path = "/" + poster_path

            poster_url = f"https://image.tmdb.org/t/p/w500{poster_path}"

            st.image(poster_url, width="stretch")
        else:
            st.info("Pôster indisponível")

        st.subheader(title)
        st.caption(genres)

        if pd.notna(rating):
            st.markdown(f"⭐ **{float(rating):.1f}/10**")
        else:
            st.caption("Avaliação indisponível")