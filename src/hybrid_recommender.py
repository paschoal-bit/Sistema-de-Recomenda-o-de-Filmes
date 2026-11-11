
import pandas as pd

from src.collaborative_recommender import recommend_movies
from src.content_recommender import recommend_movies_by_content

def normalize_title(title):
    """Padroniza títulos para facilitar comparações."""
    return str(title).strip().casefold()

def recommend_hybrid_movies(
    movie_title,
    collaborative_model,
    movie_pivot,
    movies,
    movie_vectors,
    n_recommendations=5,
):
    """
        Recommenda filmes usando uma abordagem híbrida, combinando recomendações colaborativas e baseadas em conteúdo.
    
        Args:
            movie_title (str): O título do filme para o qual as recomendações serão feitas.
            collaborative_model: O modelo de recomendação colaborativa treinado.
            movie_pivot (pd.DataFrame): A matriz de utilidade (pivot table) usada para a recomendação colaborativa.
            movies (pd.DataFrame): O DataFrame contendo informações sobre os filmes.
            movie_vectors: Os vetores de características dos filmes, usados para a recomendação baseada em conteúdo.
            n_recommendations (int): O número de recomendações a serem retornadas.
    
        Returns:
            pd.DataFrame: Um DataFrame contendo os filmes recomendados, ordenados por relevância.
        """
        # Combina as recomendações colaborativas e baseadas em conteúdo
        # Os resultados são combinados por posição no ranking, sem somar diretamente pontuações incompatíveis.

    if not isinstance(movie_title, str) or not movie_title.strip():
        raise ValueError("O título do filme não pode estar vazio.")

    if n_recommendations < 1:
        raise ValueError(
            "n_recommendations deve ser maior que zero."
        )

    target = normalize_title(movie_title)

    scores = {}
    collaborative_ranks = {}
    content_ranks = {}
    display_titles = {}

    # Busca o título correspondente no modelo colaborativo.
    collaborative_title = next(
        (
            title
            for title in movie_pivot.index
            if normalize_title(title) == target
        ),
        None,
    )

    # Busca o título correspondente no conjunto de conteúdo.
    content_matches = movies.loc[
        movies["title"].notna()
        & movies["title"].astype(str).map(normalize_title).eq(target),
        "title",
    ]

    content_title = (
        content_matches.iloc[0]
        if not content_matches.empty
        else None
    )

    # Recomendações colaborativas.
    if collaborative_title is not None:
        collaborative_results = recommend_movies(
            collaborative_title,
            collaborative_model,
            movie_pivot,
            n_recommendations=n_recommendations,
        )

        for rank, title in enumerate(
            collaborative_results, start=1
        ):
            key = normalize_title(title)

            if key == target:
                continue

            scores[key] = scores.get(key, 0) + 1 / rank
            collaborative_ranks[key] = rank
            display_titles.setdefault(key, title)

    # Recomendações baseadas em conteúdo.
    if content_title is not None:
        content_results = recommend_movies_by_content(
            content_title,
            movies,
            movie_vectors,
            n_recommendations=n_recommendations,
        )

        for rank, title in enumerate(
            content_results["title"], start=1
        ):
            key = normalize_title(title)

            if key == target:
                continue

            scores[key] = scores.get(key, 0) + 1 / rank
            content_ranks[key] = rank
            display_titles.setdefault(key, title)

    # Verifica se pelo menos um modelo recomendou filmes.
    if not scores:
        raise ValueError(
            f"Não foi possível gerar recomendações para "
            f"'{movie_title}'. Verifique se o filme existe "
            "nos dados e se há recomendações disponíveis."
        )


    # Monta a tabela final
    results = pd.DataFrame(
        [
            {
            "title": display_titles[key],
            "hybrid_score": score,
            "collaborative_rank": collaborative_ranks.get(key),
            "content_rank": content_ranks.get(key),
            }
            for key, score in scores.items()
        ]
    )


    # Ordena pela pontuação híbrida, da maior para a menor.
    results = results.sort_values(
        by="hybrid_score",
        ascending=False,
    )

    return results.head(n_recommendations).reset_index(drop=True)
