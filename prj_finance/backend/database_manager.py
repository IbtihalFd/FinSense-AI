"""
Gestionnaire de base de données
Gestion des connexions et opérations avec PostgreSQL
"""

import pandas as pd
from sqlalchemy import create_engine, text, inspect
from sqlalchemy.exc import SQLAlchemyError
import logging
import json
from datetime import datetime
from urllib.parse import quote_plus

logger = logging.getLogger(__name__)

class DatabaseManager:
    def __init__(self, db_config):
        """
        Initialisation du gestionnaire de base de données

        Args:
            db_config: Configuration de la base de données
        """
        self.db_config = db_config
        self.engine = None
        self._connect()
        logger.info("DatabaseManager initialisé")

    def _connect(self):
        """Établissement de la connexion à la base de données"""
        try:
            connection_string = (
                f"postgresql+pg8000://"
                f"{self.db_config['user']}:"
                f"{quote_plus(self.db_config['password'])}@"
                f"{self.db_config['host']}:"
                f"{self.db_config['port']}/"
                f"{self.db_config['database']}"
            )

            self.engine = create_engine(
                connection_string,
                pool_pre_ping=True,
                pool_recycle=300,
                echo=False
            )

            # Test de la connexion
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
                logger.info("Connexion à la base de données établie")

        except SQLAlchemyError as e:
            logger.error(f"Erreur de connexion à la base de données: {str(e)}")
            raise

    def save_data(self, df, table_name):
        """
        Sauvegarde d'un DataFrame dans la base de données

        Args:
            df: DataFrame à sauvegarder
            table_name: Nom de la table
        """
        try:
            logger.info(f"Sauvegarde de {len(df)} enregistrements dans {table_name}")

            # Conversion des types pour la compatibilité PostgreSQL
            df_copy = df.copy()

            # Conversion des dates
            for col in df_copy.columns:
                if pd.api.types.is_datetime64_any_dtype(df_copy[col]):
                    df_copy[col] = df_copy[col].dt.strftime('%Y-%m-%d %H:%M:%S')

            # Sauvegarde avec remplacement
            df_copy.to_sql(
                table_name,
                con=self.engine,
                if_exists='replace',
                index=False,
                chunksize=1000
            )

            logger.info(f"✅ Données sauvegardées dans {table_name}")

        except SQLAlchemyError as e:
            logger.error(f"Erreur lors de la sauvegarde: {str(e)}")
            raise

    def load_data(self, table_name, conditions=None, limit=None):
        """
        Chargement de données depuis la base de données

        Args:
            table_name: Nom de la table
            conditions: Conditions de filtrage (dict)
            limit: Nombre maximum d'enregistrements

        Returns:
            DataFrame: Données chargées
        """
        try:
            query = f"SELECT * FROM {table_name}"

            # Ajout des conditions
            if conditions:
                where_clauses = []
                for col, value in conditions.items():
                    if isinstance(value, str):
                        where_clauses.append(f"{col} = '{value}'")
                    else:
                        where_clauses.append(f"{col} = {value}")
                query += " WHERE " + " AND ".join(where_clauses)

            # Ajout de la limite
            if limit:
                query += f" LIMIT {limit}"

            logger.info(f"Exécution de la requête: {query}")

            df = pd.read_sql(query, con=self.engine)

            logger.info(f"✅ {len(df)} enregistrements chargés depuis {table_name}")
            return df

        except SQLAlchemyError as e:
            logger.error(f"Erreur lors du chargement: {str(e)}")
            raise

    def execute_query(self, query, params=None):
        """
        Exécution d'une requête SQL

        Args:
            query: Requête SQL
            params: Paramètres de la requête

        Returns:
            ResultProxy: Résultat de la requête
        """
        try:
            with self.engine.connect() as conn:
                if params:
                    result = conn.execute(text(query), params)
                else:
                    result = conn.execute(text(query))
                conn.commit()
                return result

        except SQLAlchemyError as e:
            logger.error(f"Erreur lors de l'exécution de la requête: {str(e)}")
            raise

    def get_data_status(self):
        """
        Récupération du statut des données disponibles

        Returns:
            dict: Statut des données
        """
        try:
            status = {}

            # Inspection des tables disponibles
            inspector = inspect(self.engine)
            tables = inspector.get_table_names()

            for table in tables:
                try:
                    # Comptage des enregistrements
                    query = f"SELECT COUNT(*) as count FROM {table}"
                    result = self.execute_query(query)
                    count = result.fetchone()[0]

                    # Récupération des symboles disponibles
                    query_symbols = f"SELECT DISTINCT symbol FROM {table} WHERE symbol IS NOT NULL"
                    result_symbols = self.execute_query(query_symbols)
                    symbols = [row[0] for row in result_symbols.fetchall()]

                    # Récupération de la plage de dates
                    query_dates = f"SELECT MIN(date) as min_date, MAX(date) as max_date FROM {table}"
                    result_dates = self.execute_query(query_dates)
                    dates = result_dates.fetchone()

                    status[table] = {
                        'record_count': count,
                        'symbols': symbols,
                        'date_range': {
                            'min': str(dates[0]) if dates[0] else None,
                            'max': str(dates[1]) if dates[1] else None
                        },
                        'last_updated': datetime.now().isoformat()
                    }

                except Exception as e:
                    logger.error(f"Erreur pour la table {table}: {str(e)}")
                    status[table] = {'error': str(e)}

            return status

        except SQLAlchemyError as e:
            logger.error(f"Erreur lors de la récupération du statut: {str(e)}")
            return {'error': str(e)}

    def get_portfolio_analytics(self, symbol, period='1y'):
        """
        Récupération des analyses pour un symbole

        Args:
            symbol: Symbole à analyser
            period: Période d'analyse ('1m', '3m', '6m', '1y', '2y')

        Returns:
            dict: Analyses du portefeuille
        """
        try:
            # Mapping des périodes
            period_mapping = {
                '1m': 30,
                '3m': 90,
                '6m': 180,
                '1y': 365,
                '2y': 730
            }

            days = period_mapping.get(period, 365)

            # Requête pour récupérer les données récentes
            query = f"""
                SELECT date, open, high, low, close, volume
                FROM market_data_clean
                WHERE symbol = :symbol
                AND date >= CURRENT_DATE - INTERVAL '{days} days'
                ORDER BY date DESC
                LIMIT 1000
            """

            df = pd.read_sql(query, con=self.engine, params={'symbol': symbol})

            if df.empty:
                return {'error': f'Aucune donnée trouvée pour {symbol}'}

            # Calculs d'analyses
            analytics = self._calculate_analytics(df, symbol, period)

            return analytics

        except SQLAlchemyError as e:
            logger.error(f"Erreur lors de l'analyse du portefeuille: {str(e)}")
            return {'error': str(e)}

    def _calculate_analytics(self, df, symbol, period):
        """Calcul des métriques d'analyse"""
        # Tri par date
        df['date'] = pd.to_datetime(df['date'])
        df.sort_values('date', inplace=True)

        # Calculs de base
        current_price = df['close'].iloc[-1]
        start_price = df['close'].iloc[0]
        price_change = (current_price - start_price) / start_price * 100

        # Volatilité
        returns = df['close'].pct_change().dropna()
        volatility = returns.std() * np.sqrt(252) * 100  # Annualisée

        # Moyennes mobiles
        df['ma_20'] = df['close'].rolling(20).mean()
        df['ma_50'] = df['close'].rolling(50).mean()

        # RSI (Relative Strength Index)
        def calculate_rsi(data, window=14):
            delta = data.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
            rs = gain / loss
            return 100 - (100 / (1 + rs))

        df['rsi'] = calculate_rsi(df['close'])

        # Volume moyen
        avg_volume = df['volume'].mean()

        # Performance
        cumulative_return = (df['close'] / df['close'].iloc[0] - 1) * 100

        # Résumé
        analytics = {
            'symbol': symbol,
            'period': period,
            'current_price': float(current_price),
            'price_change_percent': float(price_change),
            'volatility_percent': float(volatility),
            'average_volume': float(avg_volume),
            'rsi': float(df['rsi'].iloc[-1]) if not pd.isna(df['rsi'].iloc[-1]) else None,
            'ma_20': float(df['ma_20'].iloc[-1]) if not pd.isna(df['ma_20'].iloc[-1]) else None,
            'ma_50': float(df['ma_50'].iloc[-1]) if not pd.isna(df['ma_50'].iloc[-1]) else None,
            'max_price': float(df['close'].max()),
            'min_price': float(df['close'].min()),
            'data_points': len(df),
            'date_range': {
                'start': df['date'].min().strftime('%Y-%m-%d'),
                'end': df['date'].max().strftime('%Y-%m-%d')
            },
            'performance': {
                'cumulative_return': float(cumulative_return.iloc[-1]),
                'best_day': float(returns.max() * 100),
                'worst_day': float(returns.min() * 100)
            },
            'generated_at': datetime.now().isoformat()
        }

        return analytics

    def create_backup(self, table_name):
        """
        Création d'une sauvegarde d'une table

        Args:
            table_name: Nom de la table à sauvegarder
        """
        try:
            backup_name = f"{table_name}_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

            query = f"CREATE TABLE {backup_name} AS SELECT * FROM {table_name}"
            self.execute_query(query)

            logger.info(f"✅ Sauvegarde créée: {backup_name}")
            return backup_name

        except SQLAlchemyError as e:
            logger.error(f"Erreur lors de la sauvegarde: {str(e)}")
            raise

    def get_table_info(self, table_name):
        """
        Récupération des informations sur une table

        Args:
            table_name: Nom de la table

        Returns:
            dict: Informations sur la table
        """
        try:
            inspector = inspect(self.engine)

            # Colonnes
            columns = []
            for col in inspector.get_columns(table_name):
                columns.append({
                    'name': col['name'],
                    'type': str(col['type']),
                    'nullable': col['nullable']
                })

            # Nombre d'enregistrements
            query = f"SELECT COUNT(*) FROM {table_name}"
            result = self.execute_query(query)
            count = result.fetchone()[0]

            return {
                'table_name': table_name,
                'columns': columns,
                'record_count': count,
                'exists': True
            }

        except SQLAlchemyError as e:
            logger.error(f"Erreur lors de la récupération des infos: {str(e)}")
            return {
                'table_name': table_name,
                'exists': False,
                'error': str(e)
            }
