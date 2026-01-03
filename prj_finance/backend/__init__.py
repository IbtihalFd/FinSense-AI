"""
FinSense AI Backend Package
API backend pour l'analyse et prédiction des marchés financiers
"""

__version__ = "1.0.0"
__author__ = "FinSense AI Team"

from .app import app
from .data_collector import DataCollector
from .model_manager import ModelManager
from .recommendation_service import RecommendationService
from .database_manager import DatabaseManager

__all__ = [
    'app',
    'DataCollector',
    'ModelManager',
    'RecommendationService',
    'DatabaseManager'
]
