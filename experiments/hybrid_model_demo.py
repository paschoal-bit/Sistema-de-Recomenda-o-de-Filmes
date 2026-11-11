print("o arquivo hybrid_model_demo.py foi iniciado.")

import pandas as pd

from pathlib import Path

from src.data_processing import load_ratings_matrix
from src.collaborative_recommender import train_collaborative_model
from src.content_recommender import (
    load_movies,
    train_content_model,
)
from src.hybrid_recommender import recommend_hybrid_movies



def main():
    # Localiza a pasta do projeto
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data" / "raw"

    # 1. Carrega as avaliações e constrói a matriz colaborativa
    print("Carregando dados colaborativos...")

    movie_pivot = load_ratings_matrix(
        data_dir / "ratings_small.csv",
        data_dir / "links_small.csv",
        data_dir / "movies_metadata.csv",
    )

    print(f"Filmes na matriz: {len(movie_pivot)}")
    print(f"Usuários na martriz: {len(movie_pivot.columns)}")


    # 2. Treina o modelo colaborativo
    print("\nTreinando modelo colaborativo...")

    collaborative_model = train_collaborative_model(
        movie_pivot.values
    )


    # 3. Carrega os dados para recomendação por conteúdo
    print("\nCarregando dados de conteúdo")

    movies = load_movies(
        data_dir / "tmdb_5000_movies.csv"
    )

    print(f"Filmes no conjunto de conteúdo: {len(movies)}")


    # 4. Treina o modelo de conteúdo
    print("\nTreinando modelo de conteúdo...")

    _, movie_vectors = train_content_model(movies)


    # 5. Gera as recomendações híbridas
    movie_title = "The Dark Knight"

    print(f"\nGerando recomendações para: {movie_title}")

    recommendations = recommend_hybrid_movies(
        movie_title=movie_title,
        collaborative_model=collaborative_model,
        movie_pivot=movie_pivot,
        movies=movies,
        movie_vectors=movie_vectors,
        n_recommendations=5,
    )


    # 6. Exibe os resultados
    print("\nFilmes recomendados:")
    print("-" * 70)

    for position, (_, row) in enumerate(
        recommendations.iterrows(),
        start=1,
    ):
        collaborative_rank = (
            int(row["collaborative_rank"])
            if pd.notna(row["collaborative_rank"])
            else "-"
        )

        content_rank = (
            int(row["content_rank"])
            if pd.notna(row["content_rank"])
            else "-"
        )

        print(f"{position}. {row['title']}")
        print(f"    Pontuação híbrida: {row['hybrid_score']:.3f}")
        print(f"    Posição colaborativa: {collaborative_rank}")
        print(f"    Posição por conteúdo: {content_rank}")
        print()


if __name__ == "__main__":
    print("chamando a função main...")
    main()