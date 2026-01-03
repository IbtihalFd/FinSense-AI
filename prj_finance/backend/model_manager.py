"""
Gestionnaire de modèles d'IA
Entraînement et prédiction avec différents modèles (LSTM, Prophet, Random Forest)
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Import des modules de modèles existants
sys.path.append('modeles')
from modeles.lstm_model import LSTMModel
from modeles.prophet_model import ProphetModel

logger = logging.getLogger(__name__)

class ModelManager:
    def __init__(self):
        """Initialisation du gestionnaire de modèles"""
        self.models_dir = 'models'
        self.outputs_dir = 'outputs'
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.outputs_dir, exist_ok=True)

        # Cache des modèles chargés
        self.loaded_models = {}

        logger.info("ModelManager initialisé")

    def train_model(self, model_type, symbol, **kwargs):
        """
        Entraînement d'un modèle

        Args:
            model_type: Type de modèle ('lstm', 'prophet', 'rf')
            symbol: Symbole à entraîner
            **kwargs: Paramètres supplémentaires

        Returns:
            dict: Informations sur le modèle entraîné
        """
        logger.info(f"Entraînement du modèle {model_type} pour {symbol}")

        try:
            # Chargement des données
            data_path = 'prj_finance/data_pipeline/final_dataset_ready_for_ai.csv'
            df = pd.read_csv(data_path)

            # Filtrage par symbole
            symbol_data = df[df['symbol'] == symbol].copy()
            if symbol_data.empty:
                raise ValueError(f"Aucune donnée trouvée pour le symbole {symbol}")

            # Tri par date
            symbol_data['date'] = pd.to_datetime(symbol_data['date'])
            symbol_data.sort_values('date', inplace=True)

            if model_type == 'lstm':
                return self._train_lstm_model(symbol_data, symbol, **kwargs)
            elif model_type == 'prophet':
                return self._train_prophet_model(symbol_data, symbol, **kwargs)
            elif model_type == 'rf':
                return self._train_rf_model(symbol_data, symbol, **kwargs)
            else:
                raise ValueError(f"Type de modèle non supporté: {model_type}")

        except Exception as e:
            logger.error(f"Erreur lors de l'entraînement: {str(e)}")
            raise

    def _train_lstm_model(self, data, symbol, **kwargs):
        """Entraînement du modèle LSTM"""
        logger.info(f"Entraînement LSTM pour {symbol}")

        # Utilisation du module LSTM existant
        lstm_model = LSTMModel()

        # Préparation des données
        X_train, X_val, X_test, y_train, y_val, y_test, scaler = lstm_model.prepare_data(data)

        # Entraînement
        history = lstm_model.train(X_train, y_train, X_val, y_val)

        # Évaluation
        metrics = lstm_model.evaluate(X_test, y_test)

        # Sauvegarde du modèle
        model_path = os.path.join(self.models_dir, f'lstm_{symbol.lower()}_final.keras')
        lstm_model.save_model(model_path)

        # Sauvegarde du scaler
        scaler_path = os.path.join(self.models_dir, f'scaler_{symbol.lower()}.pkl')
        joblib.dump(scaler, scaler_path)

        # Sauvegarde des métriques
        metrics_path = os.path.join(self.models_dir, f'lstm_{symbol.lower()}_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)

        return {
            'model_type': 'lstm',
            'symbol': symbol,
            'model_path': model_path,
            'scaler_path': scaler_path,
            'metrics_path': metrics_path,
            'metrics': metrics,
            'training_history': history.history,
            'trained_at': datetime.now().isoformat()
        }

    def _train_prophet_model(self, data, symbol, **kwargs):
        """Entraînement du modèle Prophet"""
        logger.info(f"Entraînement Prophet pour {symbol}")

        # Utilisation du module Prophet existant
        prophet_model = ProphetModel()

        # Préparation des données
        prophet_data = prophet_model.prepare_data(data)

        # Entraînement
        model = prophet_model.train(prophet_data)

        # Évaluation
        metrics = prophet_model.evaluate()

        # Sauvegarde du modèle
        model_path = os.path.join(self.models_dir, f'prophet_{symbol.lower()}.json')
        prophet_model.save_model(model_path)

        # Sauvegarde des métriques
        metrics_path = os.path.join(self.models_dir, f'prophet_{symbol.lower()}_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)

        return {
            'model_type': 'prophet',
            'symbol': symbol,
            'model_path': model_path,
            'metrics_path': metrics_path,
            'metrics': metrics,
            'trained_at': datetime.now().isoformat()
        }

    def _train_rf_model(self, data, symbol, **kwargs):
        """Entraînement du modèle Random Forest"""
        logger.info(f"Entraînement Random Forest pour {symbol}")

        # Préparation des features
        features = ['open', 'high', 'low', 'volume', 'returns', 'volatility_20', 'ma_20', 'ma_50']
        target = 'close'

        # Suppression des NaN
        data_clean = data.dropna(subset=features + [target])

        # Features et target
        X = data_clean[features]
        y = data_clean[target]

        # Split temporel (80% entraînement, 20% test)
        split_idx = int(len(data_clean) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # Normalisation
        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Entraînement
        rf_model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )
        rf_model.fit(X_train_scaled, y_train)

        # Prédictions
        y_pred = rf_model.predict(X_test_scaled)

        # Métriques
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mse)

        metrics = {
            'mse': float(mse),
            'mae': float(mae),
            'rmse': float(rmse),
            'r2_score': float(r2),
            'training_samples': len(X_train),
            'test_samples': len(X_test)
        }

        # Sauvegarde du modèle
        model_path = os.path.join(self.models_dir, f'rf_{symbol.lower()}.pkl')
        joblib.dump(rf_model, model_path)

        # Sauvegarde du scaler
        scaler_path = os.path.join(self.models_dir, f'rf_scaler_{symbol.lower()}.pkl')
        joblib.dump(scaler, scaler_path)

        # Sauvegarde des métriques
        metrics_path = os.path.join(self.models_dir, f'rf_{symbol.lower()}_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)

        return {
            'model_type': 'rf',
            'symbol': symbol,
            'model_path': model_path,
            'scaler_path': scaler_path,
            'metrics_path': metrics_path,
            'metrics': metrics,
            'trained_at': datetime.now().isoformat()
        }

    def predict(self, model_type, symbol, days_ahead=30):
        """
        Génération de prédictions

        Args:
            model_type: Type de modèle
            symbol: Symbole à prédire
            days_ahead: Nombre de jours à prédire

        Returns:
            dict: Prédictions et métadonnées
        """
        logger.info(f"Génération de prédictions {model_type} pour {symbol}")

        try:
            if model_type == 'lstm':
                return self._predict_lstm(symbol, days_ahead)
            elif model_type == 'prophet':
                return self._predict_prophet(symbol, days_ahead)
            elif model_type == 'rf':
                return self._predict_rf(symbol, days_ahead)
            else:
                raise ValueError(f"Type de modèle non supporté: {model_type}")

        except Exception as e:
            logger.error(f"Erreur lors de la prédiction: {str(e)}")
            raise

    def _predict_lstm(self, symbol, days_ahead):
        """Prédictions avec LSTM"""
        # Chargement du modèle
        model_path = os.path.join(self.models_dir, f'lstm_{symbol.lower()}_final.keras')
        scaler_path = os.path.join(self.models_dir, f'scaler_{symbol.lower()}.pkl')

        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Modèle LSTM pour {symbol} non trouvé")

        lstm_model = LSTMModel()
        lstm_model.load_model(model_path)
        scaler = joblib.load(scaler_path)

        # Chargement des données récentes
        data_path = 'prj_finance/data_pipeline/final_dataset_ready_for_ai.csv'
        df = pd.read_csv(data_path)
        symbol_data = df[df['symbol'] == symbol].tail(60)  # Derniers 60 jours

        # Prédictions
        predictions, confidence = lstm_model.predict_future(symbol_data, days_ahead, scaler)

        # Dates futures
        last_date = pd.to_datetime(symbol_data['date'].max())
        future_dates = [(last_date + timedelta(days=i)).strftime('%Y-%m-%d')
                       for i in range(1, days_ahead + 1)]

        return {
            'model_type': 'lstm',
            'symbol': symbol,
            'predictions': predictions.tolist(),
            'dates': future_dates,
            'confidence': float(confidence),
            'days_ahead': days_ahead,
            'generated_at': datetime.now().isoformat()
        }

    def _predict_prophet(self, symbol, days_ahead):
        """Prédictions avec Prophet"""
        # Chargement du modèle
        model_path = os.path.join(self.models_dir, f'prophet_{symbol.lower()}.json')

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Modèle Prophet pour {symbol} non trouvé")

        prophet_model = ProphetModel()
        prophet_model.load_model(model_path)

        # Prédictions
        predictions_df = prophet_model.predict(days_ahead)

        return {
            'model_type': 'prophet',
            'symbol': symbol,
            'predictions': predictions_df['yhat'].tolist(),
            'dates': predictions_df['ds'].dt.strftime('%Y-%m-%d').tolist(),
            'confidence_lower': predictions_df['yhat_lower'].tolist(),
            'confidence_upper': predictions_df['yhat_upper'].tolist(),
            'days_ahead': days_ahead,
            'generated_at': datetime.now().isoformat()
        }

    def _predict_rf(self, symbol, days_ahead):
        """Prédictions avec Random Forest"""
        # Chargement du modèle
        model_path = os.path.join(self.models_dir, f'rf_{symbol.lower()}.pkl')
        scaler_path = os.path.join(self.models_dir, f'rf_scaler_{symbol.lower()}.pkl')

        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Modèle RF pour {symbol} non trouvé")

        rf_model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)

        # Chargement des données récentes
        data_path = 'prj_finance/data_pipeline/final_dataset_ready_for_ai.csv'
        df = pd.read_csv(data_path)
        symbol_data = df[df['symbol'] == symbol].tail(50)  # Derniers 50 jours

        predictions = []
        current_data = symbol_data.copy()

        for i in range(days_ahead):
            # Préparation des features
            features = current_data[['open', 'high', 'low', 'volume', 'returns',
                                   'volatility_20', 'ma_20', 'ma_50']].iloc[-1:]

            # Prédiction
            features_scaled = scaler.transform(features)
            pred = rf_model.predict(features_scaled)[0]
            predictions.append(float(pred))

            # Mise à jour des données pour la prochaine prédiction
            new_row = current_data.iloc[-1:].copy()
            new_row['close'] = pred
            new_row['returns'] = (pred - new_row['open']) / new_row['open']
            # Recalcul des moyennes mobiles (simplifié)
            current_data = pd.concat([current_data, new_row], ignore_index=True)

        # Dates futures
        last_date = pd.to_datetime(symbol_data['date'].max())
        future_dates = [(last_date + timedelta(days=i)).strftime('%Y-%m-%d')
                       for i in range(1, days_ahead + 1)]

        return {
            'model_type': 'rf',
            'symbol': symbol,
            'predictions': predictions,
            'dates': future_dates,
            'days_ahead': days_ahead,
            'generated_at': datetime.now().isoformat()
        }

    def get_models_status(self):
        """
        Récupération du statut des modèles disponibles

        Returns:
            dict: Statut des modèles
        """
        status = {
            'lstm_models': [],
            'prophet_models': [],
            'rf_models': []
        }

        # Scan des fichiers de modèles
        if os.path.exists(self.models_dir):
            for filename in os.listdir(self.models_dir):
                if filename.endswith('.keras') and filename.startswith('lstm_'):
                    symbol = filename.replace('lstm_', '').replace('_final.keras', '').upper()
                    status['lstm_models'].append(symbol)
                elif filename.endswith('.json') and filename.startswith('prophet_'):
                    symbol = filename.replace('prophet_', '').replace('.json', '').upper()
                    status['prophet_models'].append(symbol)
                elif filename.endswith('.pkl') and filename.startswith('rf_') and not 'scaler' in filename:
                    symbol = filename.replace('rf_', '').replace('.pkl', '').upper()
                    status['rf_models'].append(symbol)

        return status
