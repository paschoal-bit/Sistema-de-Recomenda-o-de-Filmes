# MovieRec — Sistema Híbrido de Recomendação de Filmes

Sistema de recomendação de filmes desenvolvido em **Python**, utilizando técnicas de Machine Learning para combinar filtragem colaborativa e recomendação baseada em conteúdo. A aplicação conta com uma interface interativa desenvolvida em Streamlit e integração com a API do The Movie Database (TMDB) para obtenção de pôsteres.

O MovieRec foi desenvolvido com o objetivo de explorar a construção de um sistema de recomendação híbrido, desde o processamento dos dados e treinamento dos modelos até a disponibilização das recomendações em uma aplicação web.

---

## Demonstração da aplicação

### Página inicial

A tela inicial apresenta o MovieRec e permite pesquisar um filme para receber recomendações.

![Página inicial do MovieRec](docs/images/movierec-home.png)

### Filmes em destaque

A aplicação também apresenta uma seleção de filmes em destaque, com pôsteres, títulos, gêneros e avaliações.

![Filmes em destaque](docs/images/movierec-featured-movies.png)

### Recomendações híbridas

Após pesquisar um título, o MovieRec exibe cinco recomendações com pôsteres, gêneros, avaliações e pontuação híbrida.

![Recomendações híbridas do MovieRec](docs/images/movierec-recommendations.png)

---

## Demonstração

O MovieRec permite pesquisar um filme pelo título e receber recomendações geradas pela combinação de dois métodos:

* **Filtragem colaborativa:** identifica padrões nas avaliações dos usuários para encontrar filmes relacionados.
* **Filtragem baseada em conteúdo:** identifica filmes semelhantes considerando características e informações dos filmes.

A aplicação apresenta os filmes recomendados em cartões com pôsteres, gêneros, avaliações e pontuação híbrida.

---

## Funcionalidades

* Pesquisa de filmes pelo título.
* Recomendações personalizadas por meio de um modelo híbrido.
* Filtragem colaborativa utilizando K-Nearest Neighbors (KNN).
* Recomendação baseada em conteúdo utilizando TF-IDF.
* Combinação dos resultados dos modelos por meio de Reciprocal Rank Fusion simplificada.
* Exibição de pôsteres utilizando a API do TMDB.
* Exibição de informações dos filmes, como gêneros e avaliações.
* Interface interativa desenvolvida com Streamlit.
* Testes automatizados com Pytest.

---

## Tecnologias utilizadas

| Tecnologia    | Aplicação no projeto                         |
| ------------- | -------------------------------------------- |
| Python        | Linguagem principal                          |
| Pandas        | Manipulação e processamento dos dados        |
| NumPy         | Operações numéricas                          |
| SciPy         | Estruturas e operações com matrizes esparsas |
| Scikit-learn  | Algoritmos de Machine Learning, KNN e TF-IDF |
| Streamlit     | Desenvolvimento da interface web             |
| Requests      | Requisições HTTP para a API do TMDB          |
| python-dotenv | Gerenciamento de variáveis de ambiente       |
| Pytest        | Testes automatizados                         |
| Git e GitHub  | Versionamento e hospedagem do código         |

---

## Arquitetura do projeto

O projeto está organizado de forma modular, separando a interface, os algoritmos de recomendação, o processamento dos dados, os experimentos e os testes.

```text
Sistema-de-Recomenda-o-de-Filmes/
│
├── app/
│   ├── app.py
│   ├── components/
│   │   └── movie_card.py
│   └── pages/
│       ├── __init__.py
│       ├── about.py
│       ├── home.py
│       └── recommendations.py
│
├── data/
│   └── raw/
│       └── (datasets)
│
├── experiments/
│
├── models/
│
├── notebooks/
│   └── hybrid_system.ipynb
│
├── src/
│   ├── __init__.py
│   ├── collaborative_recommender.py
│   ├── content_recommender.py
│   ├── data_processing.py
│   ├── hybrid_recommender.py
│   └── tmdb_api.py
│
├── test/
│   ├── test_collaborative.py
│   ├── test_content_recommender.py
│   ├── test_data_processing.py
│   ├── test_hybrid_recommender.py
│   └── test_recommender.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

### Responsabilidades dos principais módulos

* `app/app.py`: ponto de entrada da aplicação Streamlit.
* `app/components/movie_card.py`: componente responsável pela apresentação dos filmes.
* `src/data_processing.py`: carregamento, integração e preparação dos dados.
* `src/collaborative_recommender.py`: treinamento e geração de recomendações colaborativas.
* `src/content_recommender.py`: processamento das características dos filmes e geração de recomendações baseadas em conteúdo.
* `src/hybrid_recommender.py`: integração dos resultados dos modelos e geração da classificação híbrida.
* `src/tmdb_api.py`: comunicação com a API do TMDB para pesquisa de pôsteres.
* `notebooks/hybrid_system.ipynb`: ambiente de experimentação e desenvolvimento do sistema.
* `test/`: testes automatizados dos principais componentes do projeto.

---

## Como funciona o sistema de recomendação

O MovieRec utiliza uma abordagem híbrida, combinando duas estratégias complementares.

### 1. Filtragem colaborativa

A filtragem colaborativa utiliza o histórico de avaliações dos usuários para identificar padrões de comportamento.

O processamento dos dados constrói uma matriz de filmes por usuários, na qual cada posição representa a avaliação de determinado usuário para determinado filme.

O modelo utiliza o algoritmo **K-Nearest Neighbors (KNN)** com métrica de distância do cosseno para identificar filmes relacionados com base nos padrões de avaliação.

### 2. Filtragem baseada em conteúdo

A filtragem baseada em conteúdo considera as características dos filmes para encontrar títulos semelhantes.

O projeto utiliza informações dos filmes, incluindo gêneros e palavras-chave, para construir representações textuais com **TF-IDF (Term Frequency-Inverse Document Frequency)**.

A partir dessas representações, o modelo calcula a similaridade entre os filmes utilizando similaridade do cosseno.

### 3. Sistema híbrido

O modelo híbrido combina os resultados das recomendações colaborativas e baseadas em conteúdo.

Para isso, utiliza uma estratégia de combinação de rankings inspirada em **Reciprocal Rank Fusion (RRF)**.

A contribuição de cada modelo é calculada com base na posição ocupada pelo filme em sua respectiva lista de recomendações:

$$
Score(d) = \sum_{m \in M} \frac{1}{Rank_m(d)}
$$

Onde:

* \(d\) representa um filme recomendado.
* \(M\) representa os modelos utilizados.
* \(Rank_m(d)\) representa a posição do filme no ranking de cada modelo.

Os resultados são combinados e ordenados pela pontuação híbrida.

**Importante:** a pontuação híbrida representa a combinação das posições nos rankings dos modelos. Ela não corresponde a uma probabilidade de o usuário gostar do filme nem a uma avaliação de qualidade do filme.

---

## Conjunto de dados

O projeto utiliza conjuntos de dados relacionados a filmes e avaliações de usuários, incluindo dados do MovieLens e do TMDB.

Entre os arquivos utilizados estão:

| Arquivo                                 | Finalidade                              |
| --------------------------------------- | --------------------------------------- |
| `ratings_small.csv`                     | Avaliações realizadas pelos usuários    |
| `links_small.csv`                       | Relação entre identificadores de filmes |
| `movies_metadata.csv`                   | Metadados dos filmes                    |
| `tmdb_5000_movies.csv`                  | Informações complementares dos filmes   |
| `credits.csv` / `tmdb_5000_credits.csv` | Informações de créditos e elenco        |
| `keywords.csv`                          | Palavras-chave associadas aos filmes    |

Os conjuntos de dados utilizados estão disponíveis no Kaggle:

* [The Movies Dataset — Kaggle](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset)
* [TMDB 5000 Movie Dataset — Kaggle](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)

**Observação:** os arquivos de dados não são versionados neste repositório. Eles devem ser obtidos nas fontes correspondentes e organizados no diretório `data/raw/`, respeitando os nomes esperados pelo código.

---

## Integração com a API do TMDB

O MovieRec utiliza a API do [The Movie Database (TMDB)](https://www.themoviedb.org/) para pesquisar e obter os caminhos dos pôsteres dos filmes.

A aplicação utiliza o token de acesso da API para realizar as requisições.

### Configuração da API

1. Crie uma conta no [TMDB](https://www.themoviedb.org/).
2. Acesse as configurações da sua conta e solicite uma chave de API.
3. Obtenha o API Read Access Token.
4. Crie um arquivo chamado `.env` na raiz do projeto.
5. Adicione a seguinte variável:

```env
TMDB_ACCESS_TOKEN=seu_token_de_acesso
```

Substitua `seu_token_de_acesso` pelo token obtido na sua conta TMDB.

**Segurança:** nunca compartilhe seu token ou envie o arquivo `.env` para o GitHub. O arquivo está incluído no `.gitignore` para evitar o versionamento de credenciais.

A API é utilizada para obter os pôsteres, enquanto os dados e algoritmos de recomendação são processados localmente pelo projeto.

---

## Instalação e execução

### Pré-requisitos

* Python instalado.
* Git instalado.
* Conta no TMDB e token de acesso à API.
* Conjuntos de dados organizados no diretório `data/raw/`.

### 1. Clonar o repositório

```bash
git clone https://github.com/paschoal-bit/Sistema-de-Recomenda-o-de-Filmes.git
```

Acesse a pasta:

```bash
cd Sistema-de-Recomenda-o-de-Filmes
```

### 2. Criar um ambiente virtual

No Windows, utilizando PowerShell:

```powershell
python -m venv .venv
```

Ative o ambiente:

```powershell
.\.venv\Scripts\Activate.ps1
```

Caso necessário, permita a execução do script na sessão atual do PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

### 3. Instalar as dependências

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configurar as variáveis de ambiente

Crie o arquivo `.env` na raiz do projeto e configure o token do TMDB:

```env
TMDB_ACCESS_TOKEN=seu_token_de_acesso
```

### 5. Preparar os dados

Baixe os conjuntos de dados indicados na seção anterior e coloque os arquivos necessários em:

```text
data/raw/
```

Mantenha os nomes dos arquivos esperados pelos módulos de processamento.

### 6. Executar a aplicação

Na raiz do projeto, execute:

```bash
streamlit run app/app.py
```

A aplicação será disponibilizada localmente, normalmente em:

```text
http://localhost:8501
```

---

## Testes automatizados

O projeto utiliza Pytest para verificar o comportamento dos principais componentes do sistema.

Para executar todos os testes:

```bash
python -m pytest
```

Para executar com informações mais detalhadas:

```bash
python -m pytest -v
```

### Resultados dos testes

Na validação realizada durante o desenvolvimento, foram aprovados:

* **22 testes automatizados.**
* Verificação de processamento de dados.
* Verificação dos modelos colaborativo e baseado em conteúdo.
* Verificação do modelo híbrido.
* Verificação das funcionalidades de recomendação.

Também foi realizada a compilação dos módulos Python da aplicação:

```bash
python -m compileall src app
```

Os testes foram executados com sucesso no ambiente de desenvolvimento utilizado no projeto.

---

## Melhorias e aprendizados

O desenvolvimento do MovieRec envolveu a implementação de diferentes etapas de um projeto de Machine Learning aplicado:

* Organização de um projeto Python em módulos.
* Limpeza, transformação e integração de conjuntos de dados.
* Construção de matrizes de interação entre usuários e filmes.
* Aplicação de algoritmos de Machine Learning.
* Representação textual de dados com TF-IDF.
* Cálculo de similaridade entre filmes.
* Combinação de diferentes estratégias de recomendação.
* Criação de testes automatizados.
* Desenvolvimento de uma interface web com Streamlit.
* Integração com uma API externa.
* Versionamento e documentação de um projeto no GitHub.

---

## Próximas evoluções

O projeto pode ser expandido futuramente com funcionalidades como:

* Disponibilização da aplicação em uma plataforma de hospedagem.
* Criação de uma API própria para disponibilizar as recomendações.
* Implementação de mecanismos de avaliação da qualidade das recomendações.
* Personalização das recomendações com base no histórico individual dos usuários.
* Otimização do desempenho dos modelos e do processamento dos dados.

Essas possibilidades representam evoluções futuras e não funcionalidades atualmente disponibilizadas.

---

## Autor

**Pedro Paschoal**

Projeto desenvolvido como iniciativa prática de aprendizado e aplicação de conceitos de Python, Machine Learning, sistemas de recomendação e desenvolvimento de aplicações web.

* GitHub: [@paschoal-bit](https://github.com/paschoal-bit)
* Repositório: [MovieRec — Sistema de Recomendação de Filmes](https://github.com/paschoal-bit/Sistema-de-Recomenda-o-de-Filmes)

---

## Licença

Este projeto não possui uma licença de software especificada neste repositório. Consulte o autor antes de reutilizar ou distribuir o código.
