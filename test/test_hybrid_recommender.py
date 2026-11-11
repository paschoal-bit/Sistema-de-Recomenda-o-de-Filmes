import pandas as pd
import pytest

import src.hybrid_recommender as hybrid


def test_hybrid_combines_recommendations(monkeypatch):
    # Verifica se os dois modelos têm as recomendações combinadas

    collaborative_results = [
        "Filme A",
        "Filme B",
        "Filme C",
    ]

    content_results = pd.DataFrame({
        "title": [
            "Filme B",
            "Filme D",
            "Filme A",
        ]
    })

    monkeypatch.setattr(
        hybrid,
        "recommend_movies",
        lambda *args, **kwargs: collaborative_results,
    )

    monkeypatch.setattr(
        hybrid,
        "recommend_movies_by_content",
        lambda *args, **kwargs: content_results,
    )

    movie_pivot = pd.DataFrame(
        index=["Filme Alvo", "Filme A", "Filme B", "Filme C"]
    )

    movies = pd.DataFrame({
        "title": ["Filme Alvo", "Filme A", "Filme B", "Filme D"]
    })

    result = hybrid.recommend_hybrid_movies(
        movie_title="Filme Alvo",
        collaborative_model=None,
        movie_pivot=movie_pivot,
        movies=movies,
        movie_vectors=None,
        n_recommendations=5,
    )

    assert len(result) == 4
    assert result.iloc[0]["title"] == "Filme B"
    assert result.iloc[1]["title"] == "Filme A"
    assert result.iloc[0]["hybrid_score"] == pytest.approx(1.5)
    assert result.iloc[1]["hybrid_score"] == pytest.approx(1.333333)


def test_hybrid_works_with_only_collaborative_results(monkeypatch):
    """Verifica o funcionamento quando o filme não existe na base de conteúdo."""

    monkeypatch.setattr(
        hybrid,
        "recommend_movies",
        lambda *args, **kwargs: ["Filme A", "Filme B"],
    )

    movie_pivot = pd.DataFrame(
        index=["Filme Alvo", "Filme A", "Filme B"]
    )

    movies = pd.DataFrame({
        "title": ["Outro Filme"]
    })

    result = hybrid.recommend_hybrid_movies(
        movie_title="Filme Alvo",
        collaborative_model=None,
        movie_pivot=movie_pivot,
        movies=movies,
        movie_vectors=None,
        n_recommendations=5,
    )

    assert len(result) == 2
    assert result.iloc[0]["title"] == "Filme A"
    assert pd.isna(result.iloc[0]["content_rank"])


def test_hybrid_works_with_only_content_results(monkeypatch):
    """Verifica o funcionamento quando o filme não existe na base colaborativa."""

    content_results = pd.DataFrame({
        "title": ["Filme A", "Filme B"]
    })

    monkeypatch.setattr(
        hybrid,
        "recommend_movies_by_content",
        lambda *args, **kwargs: content_results,
    )

    movie_pivot = pd.DataFrame(
        index=["Outro Filme"]
    )

    movies = pd.DataFrame({
        "title": ["Filme Alvo", "Filme A", "Filme B"]
    })

    result = hybrid.recommend_hybrid_movies(
        movie_title="Filme Alvo",
        collaborative_model=None,
        movie_pivot=movie_pivot,
        movies=movies,
        movie_vectors=None,
        n_recommendations=5,
    )

    assert len(result) == 2
    assert result.iloc[0]["title"] == "Filme A"
    assert pd.isna(result.iloc[0]["collaborative_rank"])


def test_hybrid_rejects_empty_title():
    """Verifica se títulos vazios são rejeitados."""

    with pytest.raises(ValueError, match="não pode estar vazio"):
        hybrid.recommend_hybrid_movies(
            movie_title="   ",
            collaborative_model=None,
            movie_pivot=pd.DataFrame(),
            movies=pd.DataFrame(),
            movie_vectors=None,
        )


def test_hybrid_rejects_invalid_recommendation_count():
    """Verifica se quantidades inválidas de recomendações são rejeitadas."""

    with pytest.raises(ValueError, match="maior que zero"):
        hybrid.recommend_hybrid_movies(
            movie_title="Filme Alvo",
            collaborative_model=None,
            movie_pivot=pd.DataFrame(),
            movies=pd.DataFrame(),
            movie_vectors=None,
            n_recommendations=0,
        )


def test_hybrid_raises_when_no_model_finds_movie():
    """Verifica o comportamento quando nenhum modelo encontra o filme."""

    with pytest.raises(ValueError, match="Não foi possível gerar recomendações"):
        hybrid.recommend_hybrid_movies(
            movie_title="Filme Inexistente",
            collaborative_model=None,
            movie_pivot=pd.DataFrame(index=["Outro Filme"]),
            movies=pd.DataFrame({
                "title": ["Outro Filme"]
            }),
            movie_vectors=None,
        )