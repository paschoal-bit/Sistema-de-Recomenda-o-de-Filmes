import pandas as pd

from src.data_processing import load_ratings_matrix

def test_load_ratings_matrix(tmp_path):
# Verifica a associação dos arquivos e a matriz resultante.

    ratings_path = tmp_path / "ratings.csv"
    links_path = tmp_path / "links.csv"
    metadata_path = tmp_path / "movies.csv"

    ratings = pd.DataFrame({
        "userId": [1, 1, 2, 2],
        "movieId": [10, 20, 10, 20],
        "rating": [5.0, 4.0, 3.0, 5.0],
        "timestamp": [100, 101, 102, 103],
    })

    links = pd.DataFrame({
        "movieId": [10, 20],
        "imdbId": [111, 222],
        "tmdbId": [1000, 2000],
    })

    movies = pd.DataFrame({
        "id": [1000, 2000],
        "title": ["Filme A", "Filme B"],
    })

    ratings.to_csv(ratings_path, index=False)
    links.to_csv(links_path, index=False)
    movies.to_csv(metadata_path, index=False)

    result = load_ratings_matrix(
        ratings_path,
        links_path,
        metadata_path,
    )

    assert result.shape == (2, 2)
    assert result.loc["Filme A", 1] == 5.0
    assert result.loc["Filme A", 2] == 3.0
    assert result.loc["Filme B", 1] == 4.0
    assert result.loc["Filme B", 2] == 5.0