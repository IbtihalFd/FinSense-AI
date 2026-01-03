# FinSense AI Backend

Backend API pour la plateforme d'analyse et de prédiction des marchés financiers FinSense AI.

## Architecture

Le backend est organisé autour de plusieurs modules principaux :

- `app.py` : Application Flask principale avec les endpoints API
- `data_collector.py` : Collecte et prétraitement des données financières
- `model_manager.py` : Gestion des modèles d'IA (LSTM, Prophet, Random Forest)
- `recommendation_service.py` : Service de recommandations d'investissement
- `database_manager.py` : Gestion des connexions et opérations PostgreSQL

## Installation

1. **Prérequis** :
   - Python 3.8+
   - PostgreSQL
   - Docker (optionnel, pour la base de données)

2. **Installation des dépendances** :
   ```bash
   cd prj_finance/backend
   pip install -r requirements.txt
   ```

3. **Configuration** :
   - Copier `.env.example` vers `.env` et ajuster les variables
   - S'assurer que PostgreSQL est démarré (voir docker-compose.yml dans data_pipeline)

## Démarrage

### Démarrage rapide
```bash
python -m prj_finance.backend.app
```

### Avec Docker
```bash
cd prj_finance/data_pipeline
docker-compose up -d
cd ../backend
python -m prj_finance.backend.app
```

## API Endpoints

### Santé du système
- `GET /health` : Vérification de l'état du service

### Collecte de données
- `POST /api/data/fetch` : Récupération de données financières
- `POST /api/data/preprocess` : Prétraitement des données

### Modèles d'IA
- `POST /api/models/train` : Entraînement d'un modèle
- `POST /api/models/predict` : Génération de prédictions
- `GET /api/models/status` : Statut des modèles disponibles

### Recommandations
- `POST /api/recommendations/generate` : Génération de recommandations

### Analyses
- `GET /api/data/status` : Statut des données
- `GET /api/analytics/portfolio` : Analyses de portefeuille

## Exemples d'utilisation

### Récupération de données boursières
```bash
curl -X POST http://localhost:5000/api/data/fetch \
  -H "Content-Type: application/json" \
  -d '{
    "type": "stocks",
    "symbols": ["AAPL", "MSFT"],
    "start_date": "2023-01-01",
    "end_date": "2024-12-31"
  }'
```

### Entraînement d'un modèle
```bash
curl -X POST http://localhost:5000/api/models/train \
  -H "Content-Type: application/json" \
  -d '{
    "model_type": "lstm",
    "symbol": "AAPL"
  }'
```

### Génération de prédictions
```bash
curl -X POST http://localhost:5000/api/models/predict \
  -H "Content-Type: application/json" \
  -d '{
    "model_type": "lstm",
    "symbol": "AAPL",
    "days_ahead": 30
  }'
```

### Recommandations d'investissement
```bash
curl -X POST http://localhost:5000/api/recommendations/generate \
  -H "Content-Type: application/json" \
  -d '{
    "symbols": ["AAPL", "MSFT", "BTC/USDT"],
    "portfolio_value": 10000
  }'
```

## Structure des données

### Tables de base de données
- `stocks_raw` : Données brutes boursières
- `crypto_raw` : Données brutes crypto
- `market_data_clean` : Données prétraitées

### Modèles supportés
- **LSTM** : Réseaux de neurones récurrents pour prédictions temporelles
- **Prophet** : Modèle de prévision Facebook pour séries temporelles
- **Random Forest** : Modèle d'ensemble pour prédictions classiques

## Développement

### Tests
```bash
pytest tests/
```

### Logs
Les logs sont sauvegardés dans le dossier `logs/` avec rotation automatique.

### Variables d'environnement
- `DB_HOST` : Host de la base de données
- `DB_PORT` : Port PostgreSQL (défaut: 5434)
- `DB_USER` : Utilisateur PostgreSQL
- `DB_PASSWORD` : Mot de passe PostgreSQL
- `APP_HOST` : Host de l'application (défaut: 0.0.0.0)
- `APP_PORT` : Port de l'application (défaut: 5000)

## Déploiement

### Production
```bash
export FLASK_ENV=production
python -m prj_finance.backend.app
```

### Avec Gunicorn
```bash
gunicorn -w 4 -b 0.0.0.0:5000 "prj_finance.backend.app:app"
```

## Support

Pour toute question ou problème, consulter la documentation complète ou ouvrir une issue sur le repository GitHub.
