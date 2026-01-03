"""
Collecteur de données financières
Récupération et prétraitement des données depuis Yahoo Finance et Binance
"""

import yfinance as yf
import ccxt
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import os

logger = logging.getLogger(__name__)

class DataCollector:
    def __init__(self):
        """Initialisation du collecteur de données"""
        self.binance_exchange = ccxt.binance()
        logger.info("DataCollector initialisé")

    def fetch_yahoo_data(self, symbols, start_date, end_date):
        """
        Récupération des données boursières depuis Yahoo Finance

        Args:
            symbols: Liste des symboles boursiers
            start_date: Date de début (YYYY-MM-DD)
            end_date: Date de fin (YYYY-MM-DD)

        Returns:
            DataFrame: Données consolidées
        """
        logger.info(f"Récupération des données Yahoo pour {symbols}")

        all_data = []

        for symbol in symbols:
            try:
                logger.info(f"Téléchargement de {symbol}...")
                data = yf.download(symbol, start=start_date, end=end_date)

                if data.empty:
                    logger.warning(f"Aucune donnée trouvée pour {symbol}")
                    continue

                data.reset_index(inplace=True)
                data['Symbol'] = symbol
                data['Source'] = 'Yahoo Finance'

                # Nettoyage des colonnes
                data.columns = data.columns.str.lower()
                data.rename(columns={
                    'date': 'date',
                    'open': 'open',
                    'high': 'high',
                    'low': 'low',
                    'close': 'close',
                    'adj close': 'adj_close',
                    'volume': 'volume'
                }, inplace=True)

                all_data.append(data)
                logger.info(f"✅ {symbol}: {len(data)} enregistrements récupérés")

            except Exception as e:
                logger.error(f"Erreur lors du téléchargement de {symbol}: {str(e)}")
                continue

        if not all_data:
            raise ValueError("Aucune donnée n'a pu être récupérée")

        # Consolidation des données
        final_df = pd.concat(all_data, ignore_index=True)

        # Tri par date et symbole
        final_df.sort_values(['date', 'symbol'], inplace=True)
        final_df.reset_index(drop=True, inplace=True)

        logger.info(f"Total: {len(final_df)} enregistrements consolidés")
        return final_df

    def fetch_binance_data(self, symbols, start_date, end_date):
        """
        Récupération des données crypto depuis Binance

        Args:
            symbols: Liste des paires de trading
            start_date: Date de début (YYYY-MM-DD)
            end_date: Date de fin (YYYY-MM-DD)

        Returns:
            DataFrame: Données consolidées
        """
        logger.info(f"Récupération des données Binance pour {symbols}")

        all_data = []

        # Conversion des dates en timestamps
        start_ts = int(pd.Timestamp(start_date).timestamp() * 1000)
        end_ts = int(pd.Timestamp(end_date).timestamp() * 1000)

        for symbol in symbols:
            try:
                logger.info(f"Téléchargement de {symbol}...")

                # Récupération des données OHLCV
                ohlcv = self.binance_exchange.fetch_ohlcv(
                    symbol,
                    timeframe='1d',
                    since=start_ts,
                    limit=1000
                )

                if not ohlcv:
                    logger.warning(f"Aucune donnée trouvée pour {symbol}")
                    continue

                # Conversion en DataFrame
                df = pd.DataFrame(
                    ohlcv,
                    columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
                )

                df['date'] = pd.to_datetime(df['timestamp'], unit='ms')
                df['symbol'] = symbol
                df['source'] = 'Binance'

                # Réorganisation des colonnes
                df = df[['date', 'symbol', 'source', 'open', 'high', 'low', 'close', 'volume']]

                all_data.append(df)
                logger.info(f"✅ {symbol}: {len(df)} enregistrements récupérés")

            except Exception as e:
                logger.error(f"Erreur lors du téléchargement de {symbol}: {str(e)}")
                continue

        if not all_data:
            raise ValueError("Aucune donnée n'a pu être récupérée")

        # Consolidation des données
        final_df = pd.concat(all_data, ignore_index=True)

        # Tri par date et symbole
        final_df.sort_values(['date', 'symbol'], inplace=True)
        final_df.reset_index(drop=True, inplace=True)

        logger.info(f"Total: {len(final_df)} enregistrements consolidés")
        return final_df

    def preprocess_data(self, data_type='all'):
        """
        Prétraitement des données brutes

        Args:
            data_type: Type de données ('stocks', 'crypto', 'all')

        Returns:
            DataFrame: Données prétraitées
        """
        logger.info(f"Prétraitement des données {data_type}")

        processed_data = []

        if data_type in ['stocks', 'all']:
            # Chargement des données boursières
            try:
                stocks_df = pd.read_csv('prj_finance/data_pipeline/stocks_raw.csv')
                stocks_processed = self._preprocess_stocks_data(stocks_df)
                processed_data.append(stocks_processed)
                logger.info(f"Données boursières prétraitées: {len(stocks_processed)} enregistrements")
            except FileNotFoundError:
                logger.warning("Fichier stocks_raw.csv non trouvé")

        if data_type in ['crypto', 'all']:
            # Chargement des données crypto
            try:
                crypto_df = pd.read_csv('prj_finance/data_pipeline/crypto_raw.csv')
                crypto_processed = self._preprocess_crypto_data(crypto_df)
                processed_data.append(crypto_processed)
                logger.info(f"Données crypto prétraitées: {len(crypto_processed)} enregistrements")
            except FileNotFoundError:
                logger.warning("Fichier crypto_raw.csv non trouvé")

        if not processed_data:
            raise ValueError("Aucune donnée à prétraiter")

        # Consolidation finale
        final_df = pd.concat(processed_data, ignore_index=True)

        # Sauvegarde des données prétraitées
        output_path = 'prj_finance/data_pipeline/final_dataset_ready_for_ai.csv'
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        final_df.to_csv(output_path, index=False)

        logger.info(f"Données prétraitées sauvegardées: {output_path}")
        return final_df

    def _preprocess_stocks_data(self, df):
        """Prétraitement spécifique aux données boursières"""
        # Suppression des valeurs manquantes
        df.dropna(inplace=True)

        # Conversion des types
        df['date'] = pd.to_datetime(df['date'])
        numeric_cols = ['open', 'high', 'low', 'close', 'adj_close', 'volume']
        df[numeric_cols] = df[numeric_cols].astype(float)

        # Calcul des features techniques
        df['returns'] = df.groupby('symbol')['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df.groupby('symbol')['close'].shift(1))
        df['volatility_20'] = df.groupby('symbol')['returns'].rolling(20).std().reset_index(0, drop=True)
        df['ma_20'] = df.groupby('symbol')['close'].rolling(20).mean().reset_index(0, drop=True)
        df['ma_50'] = df.groupby('symbol')['close'].rolling(50).mean().reset_index(0, drop=True)

        # Suppression des NaN générés par les calculs
        df.dropna(inplace=True)

        return df

    def _preprocess_crypto_data(self, df):
        """Prétraitement spécifique aux données crypto"""
        # Suppression des valeurs manquantes
        df.dropna(inplace=True)

        # Conversion des types
        df['date'] = pd.to_datetime(df['date'])
        numeric_cols = ['open', 'high', 'low', 'close', 'volume']
        df[numeric_cols] = df[numeric_cols].astype(float)

        # Calcul des features techniques
        df['returns'] = df.groupby('symbol')['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df.groupby('symbol')['close'].shift(1))
        df['volatility_20'] = df.groupby('symbol')['returns'].rolling(20).std().reset_index(0, drop=True)
        df['ma_20'] = df.groupby('symbol')['close'].rolling(20).mean().reset_index(0, drop=True)
        df['ma_50'] = df.groupby('symbol')['close'].rolling(50).mean().reset_index(0, drop=True)

        # Suppression des NaN générés par les calculs
        df.dropna(inplace=True)

        return df

    def get_available_symbols(self, data_type='stocks'):
        """
        Récupération des symboles disponibles

        Args:
            data_type: Type de données ('stocks' ou 'crypto')

        Returns:
            list: Liste des symboles disponibles
        """
        try:
            if data_type == 'stocks':
                df = pd.read_csv('prj_finance/data_pipeline/stocks_raw.csv')
            elif data_type == 'crypto':
                df = pd.read_csv('prj_finance/data_pipeline/crypto_raw.csv')
            else:
                return []

            return df['symbol'].unique().tolist()

        except FileNotFoundError:
            logger.warning(f"Fichier {data_type}_raw.csv non trouvé")
            return []
