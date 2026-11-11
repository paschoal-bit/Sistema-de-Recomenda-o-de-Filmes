from pathlib import Path
from numpy import int64
import pandas as pd

def load_ratings_matrix(
        ratings_path,
        links_path,
        metadata_path,
):
    """
    Carrega a matriz de avaliações e os metadados dos filmes.

    Args:
        ratings_path (str): Caminho para o arquivo CSV contendo as avaliações.
        link_path (str): Caminho para o arquivo CSV contendo os links dos filmes.
        metadata_path (str): Caminho para o arquivo CSV contendo os metadados dos filmes.

    Returns:
        tuple: Uma tupla contendo a matriz de avaliações, os links dos filmes e os metadados dos filmes.

        Parameters 
        ----------
        ratings_path : str ou Path
            Caminho para ratings_small.csv.
        links_path : str ou Path
            Caminho para links_small.csv.
        metadata_path : str ou Path
            Caminho para movies_metadata.csv.

    Returns
    -------
    pandas.DataFrame
        Matriz com títulos nas linhas, usuários nas colunas
        e avaliações nos valores.
    """

    ratings_path = Path(ratings_path)
    links_path = Path(links_path)
    metadata_path = Path(metadata_path)

    ratings = pd.read_csv(ratings_path)
    links = pd.read_csv(links_path)
    movies = pd.read_csv(
        metadata_path,
        low_memory=False,
    )

    # Mantém apenas as colunas relevantes
    ratings = ratings[['userId', 'movieId', 'rating']]
    links = links[['movieId', 'tmdbId']]
    movies = movies[['id', 'title']]

    # Remove registros sem os identificadores necessários
    ratings = ratings.dropna(subset=['userId', 'movieId', 'rating'])

    links = links.dropna(subset=['movieId', 'tmdbId'])

    movies = movies.dropna(subset=['id', 'title'])


    # Converte os identificadores para tipos compatíveis
    ratings['movieId'] = pd.to_numeric(
        ratings['movieId'],
        errors='coerce',
    )

    links['movieId'] = pd.to_numeric(
        links['movieId'],
        errors='coerce',
    )

    movies['id'] = pd.to_numeric(
        movies['id'],
        errors='coerce',
    )

    ratings = ratings.dropna(subset=['movieId'])
    links = links.dropna(subset=['movieId', 'tmdbId'])
    movies = movies.dropna(subset=['id', "title"])

    # Padroniza os IDs para permitir o merge
    ratings['movieId'] = ratings['movieId'].astype(int64)
    links['movieId'] = links['movieId'].astype(int64)
    links['tmdbId'] = links['tmdbId'].astype(int64)
    movies['id'] = movies['id'].astype(int64)

    # Relaciona avaliações, IDs do TMDB e títulos dos filmes
    ratings = ratings.merge(
        links,
        on='movieId',
        how='inner',
    )

    ratings = ratings.merge(
        movies,
        left_on='tmdbId',
        right_on='id',
        how='inner'
    )

    # Remove registros sem informações de úteis
    ratings = ratings.dropna(subset=['userId', 'title', 'rating'])

    # Contrói a matriz de filmes por usuários.
    movie_pivot = ratings.pivot_table(
        index="title",
        columns="userId",
        values="rating",
        aggfunc="mean",
        fill_value=0,
    )

    if movie_pivot.empty:
        raise ValueError(
            "Não foi possível construir a matriz de ratings. "
            "Verifique os arquivos e os identificadores dos filmes."
        )


    return movie_pivot