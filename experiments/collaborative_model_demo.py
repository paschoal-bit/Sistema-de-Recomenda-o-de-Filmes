from pathlib import Path

from src.data_processing import load_ratings_matrix
from src.collaborative_recommender import (
    train_collaborative_model,
    recommend_movies,
)


# Localiza a raiz ddo projeto
project_root = Path(__file__).resolve().parents[1]
data_dir = project_root / "data" / "raw"


# Carrega dados e constrói a matriz de avaliações
movie_pivot = load_ratings_matrix(
    data_dir / "ratings_small.csv",
    data_dir / "links_small.csv",
    data_dir / "movies_metadata.csv",
)


print(f"Quantidade de filmes na matriz: {len(movie_pivot)}")
print(f"Quantidade de usuários: {len(movie_pivot.columns)}")

# Treina o modelo colaborativo
movie_matrix = movie_pivot.values

model = train_collaborative_model(movie_matrix)



# Escolhe um filme para testar
movie_title = "The Dark Knight"

if movie_title not in movie_pivot.index:
    matches = [
        title
        for title in movie_pivot.index
        if "dark knight" in str(title).casefold()
    ]

    if matches:
        movie_title = matches[0]
    else:
        print(
            "o filme escolhido não foi encontrado na matriz"
        )
        print("Alguns títulos disponíveis")
        print(movie_pivot.index[:10].tolist())
        raise SystemExit(1)


# Gera recomendações
recommendations = recommend_movies(
    movie_title=movie_title,
    model=model,
    movie_pivot=movie_pivot,
    n_recommendations=5,
)




# Exibe os resultados
print(f"\nFilmes recomendados para: {movie_title}")
print("-" * 45)

for position, title in enumerate(recommendations, start=1):
    print(f"{position}. {title}")