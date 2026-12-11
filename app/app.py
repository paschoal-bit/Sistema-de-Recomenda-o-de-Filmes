import sys
import requests
from pathlib import Path

import streamlit as st

# Identifica a raiz do projeto
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Adiciona a raiz ao caminho de busca do Python
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing import load_ratings_matrix
from src.collaborative_recommender import train_collaborative_model
from src.content_recommender import (
    load_movies,
    train_content_model,
)
from src.hybrid_recommender import recommend_hybrid_movies
from components.movie_card import render_movie_card

import pandas as pd

'''O @st.cache_data faz o Streamlit guardar o resultado por 24 horas,
 evitando repetir os mesmos testes a cada interação.'''
@st.cache_data(ttl=86400, show_spinner=False)
def poster_is_available(poster_path):
    """Confere se o endereço do pôster retorna uma imagem."""
    if not isinstance(poster_path, str) or not poster_path.strip():
        return False

    poster_path = poster_path.strip()

    if not poster_path.startswith("/"):
        poster_path = "/" + poster_path

    url = f"https://image.tmdb.org/t/p/w500{poster_path}"

    try:
        with requests.get(url, stream=True, timeout=5) as response:
            content_type = response.headers.get("content-type", "")
            return response.status_code == 200 and content_type.startswith("image/")
    except requests.RequestException:
        return False



def find_valid_poster(title, current_poster, metadata):
    """Procura um pôster válido pelo caminho atual ou pelo título."""

    candidates = []

    # Primeiro tenta o caminho já associado ao filme
    if isinstance(current_poster, str) and current_poster.strip():
        candidates.append(current_poster.strip())

    # Procura outras ocorrências do mesmo título nos metadados
    title_key = str(title).strip().casefold()

    matching_movies = metadata[
        metadata["title"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
        == title_key
    ]

    if "poster_path" in matching_movies.columns:
        candidates.extend(
            matching_movies["poster_path"].dropna().tolist()
        )

    # Remove caminhos repetidos
    candidates = list(dict.fromkeys(candidates))

    # Retorna o primeiro pôster que realmente funciona
    for poster in candidates:
        if poster_is_available(poster):
            return poster

    return None


@st.cache_resource(show_spinner="Preparando os modelos de recomendação...")
def load_recommender():
    data_dir = PROJECT_ROOT / "data" / "raw"

    movie_pivot = load_ratings_matrix(
        data_dir / "ratings_small.csv",
        data_dir / "links_small.csv",
        data_dir / "movies_metadata.csv",
    )

    collaborative_model = train_collaborative_model(
        movie_pivot.values
    )

    movies = load_movies(
        data_dir / "tmdb_5000_movies.csv"
    )

    _, movie_vectors = train_content_model(movies)

    return (
        movie_pivot,
        collaborative_model,
        movies,
        movie_vectors,
    )





# Configs da pagina
st.set_page_config(
    page_title="MovieRec | Recomendação de Filmes",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# estilização CSS
st.markdown("""
<style>
    .stApp {
        background-color: #080b10;
        color: #f5f5f5;
    }

    [data-testid="stSidebar"] {
        background-color: #0c1017;
        border-right: 1px solid #252b36;
    }

    .main .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .logo {
        font-size: 32px;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 5px;
    }

    .logo span {
        color: #e50914;
    }

    .subtitle {
        color: #aeb4c0;
        font-size: 14px;
        margin-bottom: 35px;
    }

    .hero {
        background:
            linear-gradient(90deg, #080b10 5%, #111a25 65%, #17202b 100%);
        border: 1px solid #252b36;
        border-radius: 16px;
        padding: 45px 35px;
        margin-bottom: 25px;
    }

    .hero h1 {
        font-size: 42px;
        line-height: 1.15;
        color: #ffffff;
        margin-bottom: 15px;
    }

    .hero p {
        font-size: 18px;
        color: #c4c9d2;
        max-width: 650px;
    }

    .section-title {
        font-size: 25px;
        font-weight: 700;
        margin-top: 30px;
        margin-bottom: 20px;
        border-left: 6px solid #e50914;
        padding-left: 14px;
    }

    div.stButton > button {
        background-color: #e50914;
        color: white;
        border: none;
        border-radius: 9px;
        font-weight: 700;
        min-height: 45px;
    }

    div.stButton > button:hover {
        background-color: #b80710;
        color: white;
    }

    [data-testid="stTextInput"] input {
        background-color: #151922;
        color: white;
        border: 1px solid #343b49;
        border-radius: 9px;
    }

    /* Esconde a navegação automática do Streamlit */
    [data-testid="stSidebarNav"] {
        display: none;
    }

    /* Melhora a leitura do menu lateral */
    [data-testid="stSidebar"] {
        color: #f5f5f5 !important;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span {
        color: #e5e7eb !important;
    }


    /* Textos principais */
    .stApp {
        color: #f5f5f5;
    }

    /* Rótulos dos campos */
    .stTextInput label {
        color: #e5e7eb !important;
    }

    /* Texto digitado */
    .stTextInput input {
        color: #ffffff !important;
    }

    /* Placeholder */
    .stTextInput input::placeholder {
        color: #9299a6 !important;
    }

    /* Texto geral */
    .stMarkdown p {
        color: #d1d5db;
    }

    /* Botão de envio do formulário */
    div[data-testid="stFormSubmitButton"] button {
        background-color: #e50914 !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 9px !important;
        font-weight: 700 !important;
        min-height: 45px;
    }

    /* Efeito ao passar o mouse */
    div[data-testid="stFormSubmitButton"] button:hover {
        background-color: #b80710 !important;
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)

# Menu lateral
with st.sidebar:
    st.markdown(
        '<div class="logo">Movie<span>Rec</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Encontre seu próximo filme favorito!</div>',
        unsafe_allow_html=True
    )

    pagina = st.radio(
        "Navegação",
        [
            "Início",
            "Sobre o Projeto",
            "Como Funciona?"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.caption("Sistema de Recomendação Híbrida")
    st.caption("Python • Machine Learning • Streamlit")


# Página inicial
if pagina == "Início":

    st.markdown("""
    <div class="hero">
        <h1>Descubra filmes incríveis<br>com a gente!</h1>
        <p>
            Nossa recomendação híbrida combina o que você gosta
            com características dos seus filmes favoritos.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Encontre seu próximo filme</div>',
        unsafe_allow_html=True
    )

    with st.form("movie_search"):
        movie_title = st.text_input(
            "Nome do filme",
            placeholder="Digite o nome de um filme..."
        )

        submitted = st.form_submit_button(
            "Buscar recomendações",
            use_container_width=True
        )

    if submitted and not movie_title.strip():
        st.warning("Digite o nome de um filme.")



    # Cartões de demonstração
    st.markdown(
        '<div class="section-title">Filmes em destaque</div>',
        unsafe_allow_html=True
    )

    # Caminho dos dados do projeto
    movies_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "tmdb_5000_movies.csv"
    )

    movies = load_movies(movies_path)

    # Carrega os caminhos dos pôsteres do segundo conjunto de dados
    metadata_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "movies_metadata.csv"
    )

    metadata = pd.read_csv(metadata_path, low_memory=False)

    # Converte os identificadores para o mesmo formato
    movies["id"] = pd.to_numeric(
        movies["id"],
        errors="coerce"
    )

    metadata["id"] = pd.to_numeric(
        metadata["id"],
        errors="coerce"
    )

    # Cria uma tabela de consulta: ID do filme -> caminho do pôster
    poster_lookup = (
        metadata.dropna(subset=["id"])
        .drop_duplicates(subset=["id"])
        .set_index("id")["poster_path"]
    )

    # Associa os pôsteres aos filmes pelo ID do TMDB
    movies["poster_path"] = movies["id"].map(poster_lookup)




    # Seleciona filmes para a seção de destaque
    featured_movies = movies.copy()

    # Mantém apenas filmes com título
    featured_movies = featured_movies.dropna(subset=["title"])

    # Prioriza filmes com pôster
    if "poster_path" in featured_movies.columns:
        with_poster = featured_movies[
            featured_movies["poster_path"]
            .fillna("")
            .astype(str)
            .str.strip()
            .ne("")
        ]

    if not with_poster.empty:
        featured_movies = with_poster

    # Prioriza filmes com pelo menos 100 avaliações, se houver essa coluna
    if "vote_count" in featured_movies.columns:
        popular_movies = featured_movies[
            featured_movies["vote_count"].fillna(0) >= 100
        ]

    if not popular_movies.empty:
        featured_movies = popular_movies

    # Ordena por popularidade, se disponível; caso contrário, pela avaliação
    if (
        "popularity" in featured_movies.columns
        and featured_movies["popularity"].notna().any()
    ):
        featured_movies = featured_movies.sort_values(
            "popularity",
            ascending=False,
        )
    elif "vote_average" in featured_movies.columns:
        featured_movies = featured_movies.sort_values(
            "vote_average",
            ascending=False,
        )

    # Testa até 20 candidatos populares e mantém apenas pôsteres válidos
    with st.spinner("Carregando filmes em destaque..."):
        candidates = featured_movies.head(150).copy()

        candidates["poster_available"] = candidates["poster_path"].apply(
            poster_is_available
        )

        featured_movies = (
            candidates[candidates["poster_available"]]
            .head(5)
        )

    featured_movies = featured_movies.head(5)

    if featured_movies.empty:
        st.warning("Não foi possível encontrar filmes para destacar")

    columns = st.columns(5)

    for column, (_, movie) in zip(
        columns,
        featured_movies.iterrows()
    ):
        with column:
            render_movie_card({
                "title": movie["title"],
                "genres": movie["genres"],
                "rating": movie["vote_average"],
                "poster_path": movie["poster_path"],
            })



    # Busca e exibição das recomendações híbridas
    if submitted and movie_title.strip():

        st.markdown(
            '<div class="section-title">Suas recomendações</div>',
            unsafe_allow_html=True
        )

        try:
            with st.spinner("Analisando os filmes e preparando suas recomendações..."):

                # Carrega os modelos treinados
                (
                    movie_pivot,
                    collaborative_model,
                    model_movies,
                    movie_vectors,
                ) = load_recommender()

                # Executa o sistema de recomendação híbrida
                recommendations = recommend_hybrid_movies(
                    movie_title=movie_title.strip(),
                    collaborative_model=collaborative_model,
                    movie_pivot=movie_pivot,
                    movies=model_movies,
                    movie_vectors=movie_vectors,
                    n_recommendations=5,
                )

            if recommendations.empty:
                st.warning(
                    "Não encontramos recomendações para esse filme."
                )

            else:
                # Cria uma chave para comparar títulos sem diferenças
                # de espaços ou letras maiúsculas/minúsculas.
                movie_catalog = movies.copy()

                movie_catalog["_title_key"] = (
                    movie_catalog["title"]
                    .astype(str)
                    .str.strip()
                    .str.casefold()
                )

                movie_catalog = (
                    movie_catalog
                    .drop_duplicates(subset="_title_key")
                    .set_index("_title_key")
                )

                columns = st.columns(5)
                displayed = 0

                for _, recommendation in recommendations.head(5).iterrows():

                    title = recommendation["title"]

                    title_key = str(title).strip().casefold()

                    # Localiza os dados visuais do filme
                    if title_key not in movie_catalog.index:
                        continue

                    movie = movie_catalog.loc[title_key]

                    poster_path = find_valid_poster(
                        title=title,
                        current_poster=movie.get("poster_path"),
                        metadata=metadata,
                    )


                    with columns[displayed]:

                        render_movie_card({
                            "title": movie["title"],
                            "genres": movie["genres"],
                            "rating": movie["vote_average"],
                            "poster_path": poster_path,
                            "hybrid_score": recommendation["hybrid_score"],
                        })

                    displayed += 1

                    if displayed == 5:
                        break

                if displayed == 0:
                    st.warning(
                        "Encontramos recomendações, mas não conseguimos "
                        "associá-las aos dados visuais dos filmes."
                    )

        except ValueError as error:
            st.warning(str(error))



# Página sobre
elif pagina == "Sobre o Projeto":

    st.title("Sobre o MovieRec")

    st.write(
        "O MovieRec é um sistema de recomendação de filmes "
        "desenvolvido em Python."
    )


# Página de funcionamento
elif pagina == "Como Funciona?":

    st.title("Como funciona a recomendação?")

    st.write(
        "O sistema combina recomendação colaborativa "
        "e recomendação baseada em conteúdo."
    )