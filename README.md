# DataPilot AI — Plateforme intelligente d'analyse de données

**Module IA avancée · Projet 8 — Agent intelligent d'analyse de données**  
**Étudiant :** [azizhraghi](https://github.com/azizhraghi)

DataPilot AI est une application full-stack qui transforme un fichier CSV en résultats analytiques vérifiables. Elle orchestre six agents spécialisés avec LangGraph, propose des visualisations interactives, sélectionne des modèles prédictifs et permet d'interroger les données en langage naturel.

![Tableau de bord DataPilot AI avec indicateurs, visualisations et suivi des agents](screenshots/analytics.png)

| Frontend | Backend | Intelligence artificielle | Évaluation |
|---|---|---|---|
| React, TypeScript, Recharts | FastAPI, Python, SQLite | LangGraph, OpenRouter, outils Pandas/NumPy | 12 tests automatisés, validation croisée, jeux de données UCI |

## Sommaire

- [Objectifs et fonctionnalités](#objectifs-et-fonctionnalités)
- [Architecture multi-agents](#architecture)
- [Installation et exécution](#installation-et-exécution)
- [Étapes de réalisation](#étapes-de-réalisation)
- [Démonstration et captures](#démonstration)
- [Évaluation expérimentale](#évaluation-expérimentale)
- [Limites et structure du projet](#limites)

## Objectifs et fonctionnalités

DataPilot AI transforme un fichier CSV en une exploration interactive, un rapport d'analyse et une comparaison rigoureuse de modèles prédictifs. Le superviseur choisit les étapes pertinentes selon l'objectif de l'utilisateur. L'assistant conversationnel planifie et exécute des outils d'analyse sur les données, vérifie les résultats et produit des tableaux et graphiques. OpenRouter peut fournir la planification et l'interprétation, tandis qu'un planificateur local permet de fonctionner sans clé API.

| Fonctionnalité | Résultat pour l'utilisateur |
|---|---|
| Importation et qualité des données | Aperçu du CSV, types, valeurs manquantes, doublons et export nettoyé. |
| Supervision dynamique | Sélection des agents selon l'objectif saisi et la cible de prédiction. |
| Analyse statistique | Statistiques descriptives, corrélations de Pearson et détection IQR des valeurs atypiques. |
| Visualisation | Histogrammes, diagrammes de fréquences, agrégations par groupe, nuages de points et matrices de corrélation. |
| Machine learning | Classification ou régression, baseline, validation croisée, choix du modèle et test final indépendant. |
| Assistant agentique | Exécution d'outils d'analyse, vérification des valeurs calculées, graphiques et réponses en langage naturel. |
| Rapports et persistance | Exports PDF, Markdown et CSV, historique des analyses restaurable dans SQLite. |

## Architecture

```mermaid
flowchart TD
    CSV[Fichier CSV] --> UI[React + TypeScript]
    UI -->|API REST et flux NDJSON| API[FastAPI]
    API --> S[Superviseur dynamique]
    S -. Planification facultative .-> L[OpenRouter LLM]
    S --> E[Agent ingénieur de données]
    E --> A[Agent analyste]
    A -->|Si prévu| V[Agent de visualisation]
    A -->|Si prévu| M[Agent machine learning]
    A -->|Audit| R[Agent de rapport]
    V -->|Si prévu| M
    V --> R
    M --> R
    R -->|Résultats JSON| API
    API --> DB[(SQLite)]
    R -. Synthèse facultative .-> L[OpenRouter LLM]
    UI -->|Questions en langage naturel| API
    API --> Q[Planificateur de requête]
    Q -. Choix outil facultatif .-> L
    Q --> T[Outil Pandas / NumPy]
    T --> C[Vérification numérique]
    C --> Z[Réponse et graphique]
    Z --> API
```

| Agent | Rôle |
|---|---|
| Superviseur | Valide les données, interprète l'objectif et choisit dynamiquement les branches du graphe. |
| Ingénieur de données | Détecte les valeurs manquantes, types et doublons ; supprime les doublons. |
| Analyste | Calcule les statistiques, corrélations et valeurs atypiques via l'IQR. |
| Visualisation | Sélectionne des histogrammes, diagrammes, nuages de points et matrices de corrélation. |
| Machine learning | Sélectionne les variables, compare les candidats et la baseline par validation croisée, puis évalue le gagnant sur un jeu de test indépendant. |
| Rapport | Assemble les résultats et demande éventuellement une interprétation au LLM. |

Les agents sont des nœuds spécialisés d'un `StateGraph` qui partagent un état typé. Les transitions conditionnelles sélectionnent la visualisation et la modélisation selon le plan. Le LLM peut proposer un plan JSON contrôlé par le serveur. L'assistant utilise un second graphe LangGraph avec les étapes planification, exécution d'un outil autorisé, vérification numérique et réponse. Les valeurs rapportées sont calculées avec Pandas et NumPy. Le modèle ne peut pas exécuter de code arbitraire.

### Fonctionnement de l'assistant agentique

```mermaid
flowchart LR
    A[Question utilisateur] --> B[Planification]
    B --> C[Outil analytique]
    C --> D[Vérification numérique]
    D -->|Preuve validée| E[Réponse et graphique]
    D -->|Échec| F[Message explicite]
```

Le planificateur choisit un outil parmi `group_by`, `correlation`, `describe`, `frequency`, `quality` et `model_results`. Par exemple, pour comparer le chiffre d'affaires par région, le service exécute une agrégation avec Pandas, vérifie chaque résultat par sélection indépendante des lignes, puis construit le graphique et la réponse. Le suivi des quatre étapes apparaît dans l'interface.

## Technologies

- Python, Pandas et NumPy pour le traitement, l'analyse et la modélisation.
- LangGraph et LangChain Core pour l'orchestration.
- React, TypeScript, Vite et Recharts pour le frontend et les graphiques interactifs.
- FastAPI et Uvicorn pour le backend HTTP, les téléchargements et le suivi des agents en temps réel (flux NDJSON).
- OpenRouter (API de chat compatible OpenAI) pour l'interprétation des résultats.
- SQLite pour l'historique local des analyses et fpdf2 pour les rapports PDF.
- Pytest pour les tests automatisés, incluant les graphes LangGraph, le backend et la restauration de l'historique.

## Installation et exécution

Python 3.11 ou supérieur et Node.js 20 ou supérieur sont recommandés.

### 1. Récupérer et préparer le projet

```bash
git clone https://github.com/azizhraghi/datapilot_ai.git
cd datapilot_ai
```

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Sous macOS/Linux, activer l'environnement via `source .venv/bin/activate` et copier `.env.example` via `cp`.

### 2. Configuration facultative du LLM

Le projet démarre sans clé API grâce au planificateur local. Pour activer OpenRouter, renseigner `OPENROUTER_API_KEY` dans `.env` ou dans les paramètres de l'application. Le modèle par défaut est `openrouter/free`. Un identifiant de modèle se terminant par `:free` peut être choisi depuis l'interface.

### 3. Lancer l'application

```powershell
npm --prefix frontend ci
npm --prefix frontend run build
python -m uvicorn backend:app --host 127.0.0.1 --port 8000
```

Ouvrir [http://127.0.0.1:8000](http://127.0.0.1:8000). FastAPI sert également les fichiers compilés de React. La documentation interactive de l'API est disponible à [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). La clé peut aussi être saisie dans les paramètres de l'interface. Le rapport local, la visualisation et la modélisation restent disponibles si l'API externe est indisponible.

### Mode développement

Dans un premier terminal, démarrer l'API :

```bash
python -m uvicorn backend:app --reload --host 127.0.0.1 --port 8000
```

Dans un second terminal, démarrer Vite :

```bash
npm --prefix frontend run dev
```

Ouvrir l'adresse indiquée par Vite (généralement `http://127.0.0.1:5173`). Vite redirige automatiquement les requêtes `/api` vers FastAPI.

Sous Windows, le script `run.ps1` permet également de lancer l'application quand les dépendances sont installées.

```powershell
.\run.ps1
```

Utiliser une clé API OpenRouter standard pour l'inférence. Une clé de gestion (« management key ») ne peut pas générer de réponses. Modèles gratuits compatibles : `openrouter/free`, `nvidia/nemotron-3-ultra-550b-a55b:free` et `google/gemma-4-31b-it:free`.

## Étapes de réalisation

1. Import CSV et jeu de données d'exemple synthétique.
2. Analyse de qualité et statistiques descriptives.
3. Implémentation du graphe et des agents spécialisés.
4. Création des visualisations adaptées aux types des colonnes.
5. Pipeline de prédiction avec sélection de variables, imputation, encodage, baseline, validation croisée et évaluation indépendante.
6. Intégration d'OpenRouter pour la planification et le rapport, puis assistant agentique avec outils et contrôle numérique.
7. Exposition de l'API FastAPI et implémentation du tableau de bord React/TypeScript.
8. Intégration du streaming de progression, de la construction de graphiques, des rapports PDF et de l'historique SQLite.
9. Tests automatisés et benchmark reproductible sur deux jeux de données UCI.

## Démonstration

1. Lancer l'application et conserver le jeu d'exemple « Retail sales demo ».
2. Sélectionner `revenue` comme cible, saisir un objectif (« Predict revenue and visualize trends »), puis lancer **Run analysis**. Essayer aussi « Quality audit » pour observer les agents optionnels ignorés.
3. Examiner les doublons, les valeurs manquantes et les graphiques.
4. Comparer les modèles par validation croisée dans **ML models**, puis examiner le résultat du holdout, les variables et les résidus.
5. Télécharger le rapport PDF dans **Reports** ou consulter un [exemple](output/pdf/datapilot_sample_report.pdf).
6. Saisir « Compare total revenue by region » dans **AI assistant**. L'assistant effectue l'agrégation, vérifie les valeurs et affiche un tableau et un graphique.
7. Dans **Visualizations**, créer un graphique groupé personnalisé, puis rouvrir l'analyse depuis **History**.
8. Utiliser le sélecteur d'exemples pour charger UCI Iris ou UCI Red Wine Quality.

### API HTTP

| Méthode | Route | Fonction |
|---|---|---|
| GET | `/api/health` | État du service et configuration IA |
| GET | `/api/datasets/demo` | Données d'exemple et aperçu |
| GET | `/api/datasets/examples/{example}` | Jeux de données UCI Iris ou Red Wine Quality |
| POST | `/api/datasets/upload` | Chargement d'un CSV (multipart) |
| POST | `/api/analyses` | Exécution des agents avec événements NDJSON |
| GET | `/api/analyses/{id}/cleaned` | Export CSV nettoyé |
| GET | `/api/analyses/{id}/report` | Export Markdown |
| GET | `/api/analyses/{id}/report.pdf` | Export PDF |
| POST | `/api/analyses/{id}/chat` | Planification, exécution et vérification d'un outil analytique |
| POST | `/api/analyses/{id}/visualize` | Construction d'un graphique personnalisé |
| GET | `/api/history` | Liste des analyses enregistrées |
| GET | `/api/history/{id}` | Restauration d'une analyse et du jeu de données |

La base SQLite locale `.datapilot/history.sqlite3` conserve les analyses explicitement lancées, les jeux de données et les résultats. L'analyse initiale du jeu de démonstration ne crée pas d'entrée d'historique. Les fichiers CSV sont limités à 10 Mo ; le cache de session conserve jusqu'à douze jeux de données et douze analyses. La clé API fournie dans l'interface est utilisée au moment de la requête et ne fait pas partie des résultats stockés. L'application est prévue pour une utilisation locale individuelle.

### Captures de l'application

Exécution sur le jeu de données synthétique (242 lignes, 7 colonnes, 2 doublons).

#### Planification dynamique

L'objectif « Quality audit » mobilise quatre agents. Le superviseur ignore les étapes de visualisation et d'entraînement qui ne sont pas nécessaires à cet audit.

![Planification dynamique d'un audit de qualité](screenshots/planner.png)

#### Assistant analytique avec preuves vérifiées

La requête « Compare total revenue by region » produit la somme par région. L'agent identifie **West** comme première région avec un total de **52 413,30**, calculé à partir des 240 lignes nettoyées. Le résultat est accompagné du graphique, du tableau et de la trace d'exécution.

![Assistant conversationnel](screenshots/assistant.png)

#### Visualisations interactives

L'utilisateur peut générer un graphique personnalisé en choisissant les colonnes, le type de graphique et la fonction d'agrégation.

![Visualisations interactives et constructeur de graphiques](screenshots/charts.png)

#### Évaluation des modèles prédictifs

![Validation croisée, test indépendant, sélection des variables et résidus](screenshots/models.png)

La démonstration compare une baseline (moyenne), la régression Ridge et les k plus proches voisins. Sur ce jeu de données et cette partition, les k plus proches voisins obtiennent un R² de validation croisée de 0,8735 (écart-type 0,0346) et un R² indépendant de 0,8398 contre -0,0475 pour la baseline.

#### Rapport et historique des analyses

![Rapport de synthèse téléchargeable](screenshots/report.png)

![Historique SQLite et analyses restaurables](screenshots/history.png)

Le [rapport PDF généré par DataPilot](output/pdf/datapilot_sample_report.pdf) réunit les indicateurs de qualité, les résultats statistiques, le plan d'agents et la comparaison des modèles.

## Évaluation expérimentale

Les résultats sont reproductibles avec la graine 42. Le modèle est choisi sur les cinq plis de l'ensemble de développement. L'ensemble de test final (environ 20 %) est réservé à l'évaluation indépendante. L'imputation, l'encodage et la sélection des variables sont ajustés à chaque pli d'entraînement.

| Jeu de données | Développement / test | Modèle retenu | Validation croisée | Test indépendant | Baseline (test) |
|---|---:|---|---|---|---|
| [UCI Iris](https://archive.ics.uci.edu/dataset/53/iris) | 119 / 30 | KNN | F1 pondéré 0,9490 | Accuracy 96,67 %, F1 0,9666 | Accuracy 33,33 %, F1 0,1667 |
| [UCI Red Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) | 1 087 / 272 | Ridge | R² 0,3410 | R² 0,3671, MAE 0,4878 | R² -0,0032, MAE 0,6699 |

Ces résultats montrent une amélioration des deux modèles par rapport à leurs baselines respectives. La classification Iris obtient une forte performance sur ce jeu de données simple. La régression de la qualité du vin présente une capacité prédictive plus modérée, ce qui illustre l'importance du choix des variables et de la complexité du problème.

![Classification Iris : validation croisée et matrice de confusion](screenshots/iris.png)

![Régression Wine Quality : baseline et résultats indépendants](screenshots/wine.png)

Le [protocole et les sources](benchmarks/README.md) et les [résultats détaillés](benchmarks/results.json) incluent également les baselines et les scores par validation croisée.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q tests
python benchmarks/run_benchmark.py
```

**Validation technique réalisée** : 12 tests automatisés réussis, compilation TypeScript/Vite réussie et vérification de l'interface avec les trois jeux de données. Les tests couvrent notamment les transitions conditionnelles, la planification LLM simulée, les calculs et leur vérification, le téléchargement PDF, la restauration SQLite et les cas de données non valides. Le service OpenRouter nécessite une clé d'inférence standard pour réaliser une validation en ligne ; les tests LLM sont actuellement exécutés avec des réponses simulées.

## Limites

- Les corrélations ne prouvent pas la causalité. Les valeurs atypiques détectées ne sont pas supprimées automatiquement.
- Une seule partition indépendante est utilisée pour la mesure finale. Les choix de variables incluent des heuristiques d'identifiants et de constantes ; les fuites de données propres au domaine restent à examiner manuellement.
- Pour les grands fichiers, la modélisation utilise un échantillon reproductible de 5 000 lignes au maximum. Les statistiques descriptives utilisent l'ensemble du CSV.
- Les données brutes restent dans l'application locale ; le schéma, l'objectif, la question et des statistiques agrégées peuvent être transmis à OpenRouter lorsque la fonctionnalité correspondante est utilisée. Le planificateur local ne prend en charge qu'un ensemble défini d'opérations analytiques. L'outil et ses preuves sont vérifiés indépendamment avant la réponse.
- Les modèles gratuits peuvent être soumis à des quotas et des interruptions.

## Structure

```text
backend.py       # API FastAPI et serveur de fichiers frontend
datapilot.py     # Graphe LangGraph et fonctions des agents
query_agent.py   # Graphe de planification et vérification des outils
ml_engine.py     # Sélection des variables et évaluation des modèles
history_store.py # Persistance SQLite
pdf_report.py    # Génération des rapports PDF
frontend/        # Application React TypeScript (Vite)
requirements.txt # Dépendances
tests/           # Tests automatisés
benchmarks/      # Données publiques, protocole et résultats expérimentaux
.env.example     # Configuration OpenRouter
run.ps1          # Lancement sous Windows
screenshots/     # Captures de démonstration réelles
```

Documentation : [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) · [OpenRouter](https://openrouter.ai/openrouter/free) · [FastAPI](https://fastapi.tiangolo.com/) · [React](https://react.dev/)
