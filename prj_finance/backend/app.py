"""
FinSense AI Backend - API principale
Application Flask pour l'analyse et prédiction des marchés financiers
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import sys
import logging
from datetime import datetime
import pandas as pd
from sqlalchemy import create_engine, text
from urllib.parse import quote_plus

# Import des modules locaux
from .data_collector import DataCollector
from .model_manager import ModelManager
from .recommendation_service import RecommendationService
from .database_manager import DatabaseManager

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/finsense_backend.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Création de l'application Flask
app = Flask(__name__)
CORS(app)  # Permettre les requêtes cross-origin

# Configuration de la base de données
DB_CONFIG = {
    'host': '127.0.0.1',
    'port': 5434,
    'user': 'postgres',
    'password': 'password',
    'database': 'finsense_db'
}

# Initialisation des services
data_collector = DataCollector()
model_manager = ModelManager()
recommendation_service = RecommendationService()
db_manager = DatabaseManager(DB_CONFIG)

@app.route('/health', methods=['GET'])
def health_check():
    """Point de terminaison de vérification de santé"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0'
    })

@app.route('/api/data/fetch', methods=['POST'])
def fetch_data():
    """Récupération des données financières"""
    try:
        data = request.get_json()
        data_type = data.get('type', 'stocks')  # 'stocks' ou 'crypto'
        symbols = data.get('symbols', ['AAPL', 'MSFT'])
        start_date = data.get('start_date', '2022-01-01')
        end_date = data.get('end_date', '2024-12-31')

        logger.info(f"Récupération des données {data_type} pour {symbols}")

        if data_type == 'stocks':
            result = data_collector.fetch_yahoo_data(symbols, start_date, end_date)
        elif data_type == 'crypto':
            result = data_collector.fetch_binance_data(symbols, start_date, end_date)
        else:
            return jsonify({'error': 'Type de données non supporté'}), 400

        # Sauvegarde en base de données
        db_manager.save_data(result, f"{data_type}_raw")

        return jsonify({
            'status': 'success',
            'message': f'Données {data_type} récupérées avec succès',
            'records_count': len(result),
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Erreur lors de la récupération des données: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/data/preprocess', methods=['POST'])
def preprocess_data():
    """Prétraitement des données"""
    try:
        data = request.get_json()
        data_type = data.get('type', 'all')  # 'stocks', 'crypto', ou 'all'

        logger.info(f"Prétraitement des données {data_type}")

        result = data_collector.preprocess_data(data_type)

        return jsonify({
            'status': 'success',
            'message': 'Données prétraitées avec succès',
            'processed_records': len(result),
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Erreur lors du prétraitement: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/models/train', methods=['POST'])
def train_model():
    """Entraînement d'un modèle"""
    try:
        data = request.get_json()
        model_type = data.get('model_type', 'lstm')  # 'lstm', 'prophet', 'rf'
        symbol = data.get('symbol', 'AAPL')

        logger.info(f"Entraînement du modèle {model_type} pour {symbol}")

        result = model_manager.train_model(model_type, symbol)

        return jsonify({
            'status': 'success',
            'message': f'Modèle {model_type} entraîné avec succès',
            'model_info': result,
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Erreur lors de l'entraînement: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/models/predict', methods=['POST'])
def make_prediction():
    """Génération de prédictions"""
    try:
        data = request.get_json()
        model_type = data.get('model_type', 'lstm')
        symbol = data.get('symbol', 'AAPL')
        days_ahead = data.get('days_ahead', 30)

        logger.info(f"Génération de prédictions {model_type} pour {symbol}")

        predictions = model_manager.predict(model_type, symbol, days_ahead)

        return jsonify({
            'status': 'success',
            'predictions': predictions,
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Erreur lors de la prédiction: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/recommendations/generate', methods=['POST'])
def generate_recommendations():
    """Génération de recommandations d'investissement"""
    try:
        data = request.get_json()
        symbols = data.get('symbols', ['AAPL', 'MSFT', 'BTC/USDT'])
        portfolio_value = data.get('portfolio_value', 10000)

        logger.info(f"Génération de recommandations pour {symbols}")

        recommendations = recommendation_service.generate_portfolio_recommendations(
            symbols, portfolio_value
        )

        return jsonify({
            'status': 'success',
            'recommendations': recommendations,
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Erreur lors de la génération des recommandations: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/data/status', methods=['GET'])
def get_data_status():
    """Statut des données disponibles"""
    try:
        status = db_manager.get_data_status()

        return jsonify({
            'status': 'success',
            'data_status': status,
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Erreur lors de la récupération du statut: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/models/status', methods=['GET'])
def get_models_status():
    """Statut des modèles disponibles"""
    try:
        status = model_manager.get_models_status()

        return jsonify({
            'status': 'success',
            'models_status': status,
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Erreur lors de la récupération du statut des modèles: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/analytics/portfolio', methods=['GET'])
def get_portfolio_analytics():
    """Analyses du portefeuille"""
    try:
        symbol = request.args.get('symbol', 'AAPL')
        period = request.args.get('period', '1y')  # 1m, 3m, 6m, 1y, 2y

        analytics = db_manager.get_portfolio_analytics(symbol, period)

        return jsonify({
            'status': 'success',
            'analytics': analytics,
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Erreur lors de l'analyse du portefeuille: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint non trouvé'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Erreur interne du serveur'}), 500

if __name__ == '__main__':
    # Création des dossiers nécessaires
    os.makedirs('logs', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)

    # Démarrage de l'application
    logger.info("Démarrage du serveur FinSense AI Backend")
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        threaded=True
    )
