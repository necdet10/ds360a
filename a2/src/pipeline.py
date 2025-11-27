"""
Ana Fraud Detection Pipeline
Training, inference ve deployment için end-to-end pipeline
"""

import os
import sys
import yaml
import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import roc_auc_score, average_precision_score
import logging
import argparse
from datetime import datetime
import warnings

# Local imports - verdiğin kodlara göre düzenlendi
from preprocessing import FeaturePreprocessor, ImbalanceHandler
from evaluation import FraudEvaluator

try:
    from explainability_clean import ModelExplainer
    EXPLAINER_AVAILABLE = True
except ImportError:
    print("⚠️ Explainability module import hatası")
    ModelExplainer = None
    EXPLAINER_AVAILABLE = False

warnings.filterwarnings('ignore')

# Global logger
logger = logging.getLogger(__name__)


class FraudDetectionPipeline:
    """End-to-end Fraud Detection Pipeline"""
    
    def __init__(self, config_path="config/config.yaml"):
        """
        Args:
            config_path (str): Configuration dosyası yolu
        """
        self.config = self._load_config(config_path)
        self._setup_logging()
        self._setup_mlflow()
        
        # Pipeline components
        self.preprocessor = None
        self.models = {}
        self.evaluators = {}
        self.explainer = None
        
        # Data holders
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_processed = None
        self.X_test_processed = None
        self.y_train_processed = None
        self.y_test_processed = None
        self.X_train_balanced = None
        self.y_train_balanced = None
        
        logger.info("Fraud Detection Pipeline initialized")
    
    def _load_config(self, config_path):
        """Configuration dosyasını yükle"""
        try:
            with open(config_path, 'r') as file:
                config = yaml.safe_load(file)
            logger.info(f"Config loaded from {config_path}")
            return config
        except FileNotFoundError:
            logger.warning(f"Config file not found: {config_path}, using defaults")
            return self._get_default_config()
    
    def _get_default_config(self):
        """Default configuration"""
        return {
            'data': {
                'test_size': 0.3,
                'random_state': 42,
                'stratify': True,
                'validation': {
                    'required_columns': ['Class'],
                    'class_values': [0, 1],
                    'amount_min': 0,
                    'amount_max': 1000000
                }
            },
            'preprocessing': {
                'scaling_method': 'robust',
                'encoding_method': 'onehot'
            },
            'imbalance': {
                'method': 'smote',
                'sampling_strategy': 'auto',
                'random_state': 42
            },
            'models': {
                'random_forest': {
                    'n_estimators': 100,
                    'max_depth': 10,
                    'random_state': 42,
                    'n_jobs': -1
                },
                'logistic_regression': {
                    'random_state': 42,
                    'max_iter': 1000
                },
                'isolation_forest': {
                    'n_estimators': 200,
                    'contamination': 'auto',
                    'random_state': 42,
                    'n_jobs': -1
                },
                'lof': {
                    'n_neighbors': 35,
                    'contamination': 'auto',
                    'novelty': True
                }
            },
            'evaluation': {
                'min_roc_auc': 0.7,
                'min_pr_auc': 0.3
            },
            'explainability': {
                'shap': {
                    'explainer_type': 'tree',
                    'max_evals': 100,
                    'max_samples': 50
                }
            },
            'logging': {
                'level': 'INFO',
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                'file_logging': True,
                'log_file': 'logs/pipeline.log'
            },
            'mlflow': {
                'tracking_uri': 'sqlite:///mlflow.db',
                'experiment_name': 'fraud_detection',
                'autolog': {'sklearn': True}
            }
        }
    
    def _setup_logging(self):
        """Logging setup"""
        global logger
        log_config = self.config.get('logging', {})
        log_level = getattr(logging, log_config.get('level', 'INFO'))
        log_format = log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        logging.basicConfig(level=log_level, format=log_format)
        logger = logging.getLogger(__name__)
        
        # File logging
        if log_config.get('file_logging', False):
            os.makedirs('logs', exist_ok=True)
            file_handler = logging.FileHandler(log_config.get('log_file', 'logs/pipeline.log'))
            file_handler.setFormatter(logging.Formatter(log_format))
            logger.addHandler(file_handler)
    
    def _setup_mlflow(self):
        """MLflow setup"""
        mlflow_config = self.config.get('mlflow', {})
        
        # Set tracking URI
        tracking_uri = mlflow_config.get('tracking_uri', 'sqlite:///mlflow.db')
        mlflow.set_tracking_uri(tracking_uri)
        
        # Set experiment
        experiment_name = mlflow_config.get('experiment_name', 'fraud_detection')
        mlflow.set_experiment(experiment_name)
        
        # Auto-logging
        if mlflow_config.get('autolog', {}).get('sklearn', True):
            mlflow.sklearn.autolog()
        
        logger.info(f"MLflow configured - Experiment: {experiment_name}")
    def load_data(self, data_path=None, synthetic=False, download_with_kagglehub=False):
        """
        Veri yükleme - download_data.py'deki mantığı kullanır
        
        Args:
            data_path (str): Veri dosyası yolu
            synthetic (bool): Synthetic data kullan
            download_with_kagglehub (bool): KaggleHub ile otomatik indirme
        """
        if download_with_kagglehub:
            logger.info("KaggleHub ile Credit Card Fraud dataset indiriliyor...")
            try:
                import kagglehub
                path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
                csv_file = os.path.join(path, "creditcard.csv")
                
                if os.path.exists(csv_file):
                    data = pd.read_csv(csv_file)
                    logger.info(f"✅ KaggleHub dataset yüklendi: {data.shape}")
                else:
                    logger.warning("KaggleHub'dan CSV bulunamadı, synthetic data kullanılıyor")
                    data = self._generate_synthetic_data()
            except Exception as e:
                logger.error(f"KaggleHub indirme hatası: {e}, synthetic data kullanılıyor")
                data = self._generate_synthetic_data()
        
        elif data_path and os.path.exists(data_path):
            logger.info(f"Veri yükleniyor: {data_path}")
            data = pd.read_csv(data_path)
            logger.info(f"✅ Veri yüklendi: {data.shape}")
        
        elif synthetic or data_path is None:
            logger.info("Synthetic fraud data oluşturuluyor...")
            data = self._generate_synthetic_data()
        
        else:
            raise FileNotFoundError(f"Veri dosyası bulunamadı: {data_path}")
        
        # Data validation
        self._validate_data(data)
        
        # Train-test split
        assert 'Class' in data.columns, "Hedef kolon 'Class' bulunamadı!"
        
        X = data.drop('Class', axis=1, errors='ignore')
        y = data['Class'].astype(int)
        
        test_size = self.config['data']['test_size']
        random_state = self.config['data']['random_state']
        stratify = y if self.config['data'].get('stratify', True) else None
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state, 
            stratify=stratify
        )
        
        logger.info(f"📊 Data split - Train: {len(self.X_train)}, Test: {len(self.X_test)}")
        logger.info(f"📊 Train fraud rate: {self.y_train.mean():.4f}")
        logger.info(f"📊 Test fraud rate: {self.y_test.mean():.4f}")
        
        return data
    
    def _generate_synthetic_data(self, n_samples=5000):
        """
        Synthetic fraud data oluştur
        Basit ama gerçekçi fraud patterns içerir
        """
        np.random.seed(self.config['data']['random_state'])
        
        # Normal transactions (95%)
        n_normal = int(n_samples * 0.95)
        normal_data = {
            'Amount': np.random.lognormal(2, 1, n_normal),
            'Time': np.random.randint(0, 86400, n_normal),
            'Merchant_Category': np.random.choice(['grocery', 'gas', 'restaurant', 'retail'], n_normal),
            'Customer_Age': np.random.randint(18, 80, n_normal),
            'Is_Weekend': np.random.choice([0, 1], n_normal, p=[0.7, 0.3]),
            'Transaction_Count_Day': np.random.poisson(3, n_normal),
            'Class': np.zeros(n_normal, dtype=int)
        }
        
        # Fraud transactions (5%)
        n_fraud = n_samples - n_normal
        fraud_data = {
            'Amount': np.random.lognormal(4, 2, n_fraud),  # Higher amounts
            'Time': np.random.randint(0, 86400, n_fraud),
            'Merchant_Category': np.random.choice(['online', 'atm', 'international'], n_fraud),
            'Customer_Age': np.random.randint(25, 60, n_fraud),
            'Is_Weekend': np.random.choice([0, 1], n_fraud, p=[0.4, 0.6]),
            'Transaction_Count_Day': np.random.poisson(8, n_fraud),
            'Class': np.ones(n_fraud, dtype=int)
        }
        
        # Combine
        data = {}
        for key in normal_data.keys():
            data[key] = np.concatenate([normal_data[key], fraud_data[key]])
        
        df = pd.DataFrame(data)
        
        # Add some missing values
        missing_indices = np.random.choice(df.index, int(len(df) * 0.02), replace=False)
        df.loc[missing_indices, 'Customer_Age'] = np.nan
        
        logger.info(f"✅ Synthetic data oluşturuldu: {df.shape}")
        return df
    
    def _validate_data(self, data):
        """Data validation - download_data.py mantığı"""
        validation_config = self.config.get('data', {}).get('validation', {})
        
        # Required columns
        required_cols = validation_config.get('required_columns', ['Class'])
        missing_cols = [col for col in required_cols if col not in data.columns]
        
        if missing_cols:
            raise ValueError(f"❌ Eksik kolonlar: {missing_cols}")
        
        # Class values
        if 'Class' in data.columns:
            valid_classes = validation_config.get('class_values', [0, 1])
            invalid_classes = [c for c in data['Class'].unique() if c not in valid_classes]
            
            if invalid_classes:
                raise ValueError(f"❌ Geçersiz class değerleri: {invalid_classes}")
        
        # Amount validation (if exists)
        if 'Amount' in data.columns:
            min_amount = validation_config.get('amount_min', 0)
            max_amount = validation_config.get('amount_max', 1000000)
            
            if data['Amount'].min() < min_amount or data['Amount'].max() > max_amount:
                logger.warning(f"⚠️ Amount değerleri beklenen aralık dışında [{min_amount}, {max_amount}]")
        
        logger.info("✅ Data validation tamamlandı")
    
    def preprocess_data(self):
        """
        Data preprocessing - preprocessing.py'deki FeaturePreprocessor kullanır
        """
        logger.info("="*60)
        logger.info("DATA PREPROCESSING")
        logger.info("="*60)
        
        preprocessing_config = self.config.get('preprocessing', {})
        
        # Initialize preprocessor
        self.preprocessor = FeaturePreprocessor(
            scaling_method=preprocessing_config.get('scaling_method', 'robust'),
            encoding_method=preprocessing_config.get('encoding_method', 'onehot')
        )
        
        # Preprocess training data
        train_data = pd.concat([self.X_train.reset_index(drop=True), 
                                self.y_train.reset_index(drop=True).rename('Class')], axis=1)
        train_processed = self.preprocessor.fit_transform(train_data, target_col='Class')
        
        self.y_train_processed = train_processed['Class'].astype(int)
        self.X_train_processed = train_processed.drop('Class', axis=1)
        
        # Preprocess test data
        test_data = pd.concat([self.X_test.reset_index(drop=True), 
                               self.y_test.reset_index(drop=True).rename('Class')], axis=1)
        test_processed = self.preprocessor.transform(test_data, target_col='Class')
        
        self.y_test_processed = test_processed['Class'].astype(int)
        self.X_test_processed = test_processed.drop('Class', axis=1)
        
        logger.info(f"✅ Preprocessing tamamlandı")
        logger.info(f"   Train processed: {self.X_train_processed.shape}")
        logger.info(f"   Test processed: {self.X_test_processed.shape}")
        logger.info(f"   Features: {self.X_train_processed.shape[1]}")
        
        # Handle class imbalance - preprocessing.py'deki ImbalanceHandler kullanır
        imbalance_config = self.config.get('imbalance', {})
        method = imbalance_config.get('method', 'smote')
        
        logger.info(f"\n🔄 Class balancing: {method.upper()}")
        
        if method == 'smote':
            self.X_train_balanced, self.y_train_balanced = ImbalanceHandler.apply_smote(
                self.X_train_processed,
                self.y_train_processed,
                sampling_strategy=imbalance_config.get('sampling_strategy', 'auto'),
                random_state=imbalance_config.get('random_state', 42)
            )
        elif method == 'adasyn':
            self.X_train_balanced, self.y_train_balanced = ImbalanceHandler.apply_adasyn(
                self.X_train_processed,
                self.y_train_processed,
                sampling_strategy=imbalance_config.get('sampling_strategy', 'auto'),
                random_state=imbalance_config.get('random_state', 42)
            )
        elif method == 'smotetomek':
            self.X_train_balanced, self.y_train_balanced = ImbalanceHandler.apply_smotetomek(
                self.X_train_processed,
                self.y_train_processed,
                sampling_strategy=imbalance_config.get('sampling_strategy', 'auto'),
                random_state=imbalance_config.get('random_state', 42)
            )
        else:
            # No balancing
            self.X_train_balanced = self.X_train_processed
            self.y_train_balanced = self.y_train_processed
        
        logger.info(f"✅ Class balancing tamamlandı")
        logger.info(f"   Original: {len(self.y_train_processed)} samples")
        logger.info(f"   Balanced: {len(self.y_train_balanced)} samples")
        logger.info(f"   Fraud rate: {self.y_train_balanced.mean():.4f}")
    def train_models(self):
        """
        Model training - outlier_detection.py'deki modelleri kullanır
        """
        logger.info("="*60)
        logger.info("MODEL TRAINING")
        logger.info("="*60)
        
        models_config = self.config.get('models', {})
        
        with mlflow.start_run(run_name=f"fraud_detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            # Log parameters
            mlflow.log_params({
                'data_size': len(self.X_train_balanced),
                'n_features': self.X_train_balanced.shape[1],
                'preprocessing_method': self.config.get('preprocessing', {}).get('scaling_method', 'robust'),
                'imbalance_method': self.config.get('imbalance', {}).get('method', 'smote')
            })
            
            for model_name, model_params in models_config.items():
                logger.info(f"\n🔄 Training {model_name}...")
                
                try:
                    # Initialize model
                    if model_name == 'random_forest':
                        model = RandomForestClassifier(**model_params)
                    elif model_name == 'logistic_regression':
                        model = LogisticRegression(**model_params)
                    elif model_name == 'isolation_forest':
                        model = IsolationForest(**model_params)
                    elif model_name == 'lof':
                        model = LocalOutlierFactor(**model_params)
                    else:
                        logger.warning(f"⚠️ Bilinmeyen model: {model_name}")
                        continue
                    
                    # Train model
                    if model_name in ['isolation_forest', 'lof']:
                        # Unsupervised models - sadece X ile fit
                        model.fit(self.X_train_balanced)
                        logger.info(f"   ✅ {model_name} trained (unsupervised)")
                    else:
                        # Supervised models
                        model.fit(self.X_train_balanced, self.y_train_balanced)
                        logger.info(f"   ✅ {model_name} trained (supervised)")
                        
                        # Cross validation
                        try:
                            cv_scores = cross_val_score(
                                model, 
                                self.X_train_balanced, 
                                self.y_train_balanced,
                                cv=5, 
                                scoring='roc_auc',
                                n_jobs=-1
                            )
                            mlflow.log_metric(f"{model_name}_cv_roc_auc_mean", cv_scores.mean())
                            mlflow.log_metric(f"{model_name}_cv_roc_auc_std", cv_scores.std())
                            logger.info(f"   📊 CV ROC-AUC: {cv_scores.mean():.4f} (±{cv_scores.std()*2:.4f})")
                        except Exception as cv_error:
                            logger.warning(f"   ⚠️ CV atlandı: {cv_error}")
                    
                    self.models[model_name] = model
                    
                except Exception as e:
                    logger.error(f"   ❌ {model_name} training hatası: {e}")
                    continue
        
        logger.info(f"\n✅ Toplam {len(self.models)} model eğitildi")
    
    def evaluate_models(self):
        """
        Model evaluation - evaluation.py'deki FraudEvaluator kullanır
        """
        logger.info("="*60)
        logger.info("MODEL EVALUATION")
        logger.info("="*60)
        
        evaluation_config = self.config.get('evaluation', {})
        
        for model_name, model in self.models.items():
            logger.info(f"\n📊 Evaluating {model_name}...")
            
            try:
                # Initialize evaluator
                evaluator = FraudEvaluator(model, model_name)
                
                # Get predictions
                if model_name == 'isolation_forest':
                    # outlier_detection.py mantığı: -1 = anomali, 1 = normal
                    # Skorları ters çevir: yüksek skor = anomali
                    y_pred_scores = -model.decision_function(self.X_test_processed)
                    y_pred = (model.predict(self.X_test_processed) == -1).astype(int)
                    
                elif model_name == 'lof':
                    # LOF için score_samples kullan
                    y_pred_scores = -model.score_samples(self.X_test_processed)
                    y_pred = (model.predict(self.X_test_processed) == -1).astype(int)
                    
                else:
                    # Supervised models
                    y_pred_scores = model.predict_proba(self.X_test_processed)[:, 1]
                    y_pred = model.predict(self.X_test_processed)
                
                # Evaluate
                results = evaluator.evaluate_binary_classification(
                    self.X_test_processed,
                    self.y_test_processed,
                    y_pred_proba=y_pred_scores
                )
                
                self.evaluators[model_name] = evaluator
                
                # Log metrics to MLflow
                with mlflow.start_run(nested=True, run_name=f"eval_{model_name}"):
                    mlflow.log_params(model.get_params() if hasattr(model, 'get_params') else {})
                    mlflow.log_metrics({
                        f"{model_name}_roc_auc": results['roc_auc'],
                        f"{model_name}_pr_auc": results['pr_auc'],
                        f"{model_name}_f1_score": results['f1_score'],
                        f"{model_name}_precision": results['precision'],
                        f"{model_name}_recall": results['recall']
                    })
                    
                    # Log model (supervised only)
                    if model_name not in ['isolation_forest', 'lof']:
                        mlflow.sklearn.log_model(model, f"{model_name}_model")
                
                # Print results
                logger.info(f"   ROC-AUC: {results['roc_auc']:.4f}")
                logger.info(f"   PR-AUC:  {results['pr_auc']:.4f}")
                logger.info(f"   F1:      {results['f1_score']:.4f}")
                logger.info(f"   Precision: {results['precision']:.4f}")
                logger.info(f"   Recall:    {results['recall']:.4f}")
                
                # Check thresholds
                min_roc_auc = evaluation_config.get('min_roc_auc', 0.7)
                min_pr_auc = evaluation_config.get('min_pr_auc', 0.3)
                
                if results['roc_auc'] < min_roc_auc:
                    logger.warning(f"   ⚠️ ROC-AUC ({results['roc_auc']:.4f}) < threshold ({min_roc_auc})")
                
                if results['pr_auc'] < min_pr_auc:
                    logger.warning(f"   ⚠️ PR-AUC ({results['pr_auc']:.4f}) < threshold ({min_pr_auc})")
                
            except Exception as e:
                logger.error(f"   ❌ {model_name} evaluation hatası: {e}")
                continue
        
        logger.info(f"\n✅ Evaluation tamamlandı")
    
    def explain_models(self, model_name='random_forest'):
        """
        Model explainability - explainability_clean.py'deki ModelExplainer kullanır
        """
        if not EXPLAINER_AVAILABLE:
            logger.warning("⚠️ ModelExplainer mevcut değil - explainability atlanıyor")
            return None, None
        
        if model_name not in self.models:
            logger.error(f"❌ Model {model_name} bulunamadı")
            return None, None
        
        # Unsupervised modeller için explainability desteklenmiyor
        if model_name in ['isolation_forest', 'lof']:
            logger.warning(f"⚠️ {model_name} için explainability desteklenmiyor")
            return None, None
        
        logger.info("="*60)
        logger.info(f"MODEL EXPLAINABILITY: {model_name}")
        logger.info("="*60)
        
        try:
            # Initialize explainer
            self.explainer = ModelExplainer(
                self.models[model_name],
                self.X_train_balanced,
                feature_names=list(self.X_train_processed.columns),
                class_names=['Normal', 'Fraud']
            )
            
            # SHAP analysis
            explainer_config = self.config.get('explainability', {}).get('shap', {})
            max_samples = explainer_config.get('max_samples', 50)
            
            logger.info("\n🔍 SHAP analysis başlatılıyor...")
            
            # Initialize SHAP
            if self.explainer.initialize_shap(explainer_type=explainer_config.get('explainer_type', 'tree')):
                # Compute SHAP values
                shap_values, X_sample = self.explainer.compute_shap_values(
                    self.X_test_processed,
                    max_samples=max_samples
                )
                
                if shap_values is not None:
                    # Generate plots
                    logger.info("   📊 SHAP summary plot oluşturuluyor...")
                    self.explainer.plot_shap_summary(X_sample)
                    logger.info("   ✅ SHAP analysis tamamlandı")
                else:
                    logger.warning("   ⚠️ SHAP values hesaplanamadı")
            
            # Permutation importance (her zaman çalışır)
            logger.info("\n🔍 Permutation importance hesaplanıyor...")
            perm_importance = self.explainer.permutation_importance(
                self.X_test_processed,
                self.y_test_processed
            )
            
            if perm_importance is not None:
                logger.info("   ✅ Permutation importance tamamlandı")
            
            # LIME (optional - tek instance için)
            if self.explainer.initialize_lime():
                logger.info("\n🔍 LIME explanation (örnek instance)...")
                self.explainer.explain_instance_lime(self.X_test_processed, instance_idx=0)
                logger.info("   ✅ LIME explanation tamamlandı")
            
            return self.explainer, perm_importance
            
        except Exception as e:
            logger.error(f"❌ Explainability hatası: {e}")
            return None, None
    def save_models(self, save_path="models/"):
        """
        Model ve preprocessor kaydetme
        """
        logger.info("="*60)
        logger.info("SAVING MODELS")
        logger.info("="*60)
        
        os.makedirs(save_path, exist_ok=True)
        
        try:
            # Save preprocessor
            preprocessor_path = os.path.join(save_path, 'preprocessor.pkl')
            joblib.dump(self.preprocessor, preprocessor_path)
            logger.info(f"✅ Preprocessor saved: {preprocessor_path}")
            
            # Save models
            for model_name, model in self.models.items():
                model_path = os.path.join(save_path, f'{model_name}_model.pkl')
                joblib.dump(model, model_path)
                logger.info(f"✅ {model_name} saved: {model_path}")
            
            # Save feature info
            feature_info = {
                'feature_names': list(self.X_train_processed.columns),
                'n_features': len(self.X_train_processed.columns),
                'preprocessing_config': self.config.get('preprocessing', {}),
                'timestamp': datetime.now().isoformat()
            }
            feature_info_path = os.path.join(save_path, 'feature_info.pkl')
            joblib.dump(feature_info, feature_info_path)
            logger.info(f"✅ Feature info saved: {feature_info_path}")
            
            # Save config
            config_path = os.path.join(save_path, 'pipeline_config.yaml')
            with open(config_path, 'w') as f:
                yaml.dump(self.config, f)
            logger.info(f"✅ Config saved: {config_path}")
            
            logger.info(f"\n✅ Tüm modeller kaydedildi: {save_path}")
            
        except Exception as e:
            logger.error(f"❌ Model kaydetme hatası: {e}")
    
    def load_models(self, load_path="models/"):
        """
        Model ve preprocessor yükleme
        """
        logger.info("="*60)
        logger.info("LOADING MODELS")
        logger.info("="*60)
        
        try:
            # Load preprocessor
            preprocessor_path = os.path.join(load_path, 'preprocessor.pkl')
            if os.path.exists(preprocessor_path):
                self.preprocessor = joblib.load(preprocessor_path)
                logger.info(f"✅ Preprocessor loaded: {preprocessor_path}")
            else:
                logger.warning(f"⚠️ Preprocessor bulunamadı: {preprocessor_path}")
            
            # Load models
            model_files = [f for f in os.listdir(load_path) if f.endswith('_model.pkl')]
            for model_file in model_files:
                model_name = model_file.replace('_model.pkl', '')
                model_path = os.path.join(load_path, model_file)
                self.models[model_name] = joblib.load(model_path)
                logger.info(f"✅ {model_name} loaded: {model_path}")
            
            # Load feature info
            feature_info_path = os.path.join(load_path, 'feature_info.pkl')
            if os.path.exists(feature_info_path):
                feature_info = joblib.load(feature_info_path)
                logger.info(f"✅ Feature info loaded: {feature_info['n_features']} features")
            
            logger.info(f"\n✅ Toplam {len(self.models)} model yüklendi: {load_path}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Model yükleme hatası: {e}")
            return False
    
    def predict(self, data, model_name='random_forest'):
        """
        Prediction - yeni data için tahmin
        
        Args:
            data (pd.DataFrame): Input data
            model_name (str): Model adı
            
        Returns:
            tuple: (predictions, probabilities)
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} bulunamadı. Mevcut modeller: {list(self.models.keys())}")
        
        if self.preprocessor is None:
            raise ValueError("Preprocessor yüklenmemiş. Önce load_models() veya preprocess_data() çalıştırın")
        
        # Preprocess data
        data_processed = self.preprocessor.transform(data)
        
        # Remove Class column if exists
        if 'Class' in data_processed.columns:
            data_processed = data_processed.drop('Class', axis=1)
        
        # Make prediction
        model = self.models[model_name]
        
        if model_name == 'isolation_forest':
            # Isolation Forest: -1 = outlier, 1 = normal
            predictions = model.predict(data_processed)
            predictions = (predictions == -1).astype(int)  # Convert to 0/1
            scores = -model.decision_function(data_processed)  # Higher = more anomalous
            # Normalize scores to [0, 1] range
            probabilities = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
            
        elif model_name == 'lof':
            # LOF: -1 = outlier, 1 = normal
            predictions = model.predict(data_processed)
            predictions = (predictions == -1).astype(int)
            scores = -model.score_samples(data_processed)
            probabilities = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
            
        else:
            # Supervised models
            predictions = model.predict(data_processed)
            probabilities = model.predict_proba(data_processed)[:, 1]
        
        return predictions, probabilities
    
    def _find_best_model(self):
        """En iyi modeli bul (ROC-AUC'ye göre)"""
        best_model = None
        best_score = 0
        
        for model_name, evaluator in self.evaluators.items():
            if evaluator.results and 'roc_auc' in evaluator.results:
                roc_auc = evaluator.results['roc_auc']
                if roc_auc > best_score:
                    best_score = roc_auc
                    best_model = model_name
        
        if best_model:
            logger.info(f"\n🏆 Best model: {best_model} (ROC-AUC: {best_score:.4f})")
        else:
            logger.warning("⚠️ Best model bulunamadı, random_forest kullanılıyor")
            best_model = 'random_forest'
        
        return best_model
    
    def run_full_pipeline(self, data_path=None, save_models=True, use_kagglehub=False):
        """
        Full pipeline execution - tüm adımları çalıştır
        
        Args:
            data_path (str): Veri dosyası yolu
            save_models (bool): Modelleri kaydet
            use_kagglehub (bool): KaggleHub ile veri indir
            
        Returns:
            bool: Success/failure
        """
        logger.info("="*60)
        logger.info("FRAUD DETECTION FULL PIPELINE")
        logger.info("="*60)
        
        try:
            # 1. Load data
            logger.info("\n[1/6] Loading data...")
            self.load_data(
                data_path=data_path,
                synthetic=(data_path is None and not use_kagglehub),
                download_with_kagglehub=use_kagglehub
            )
            
            # 2. Preprocess
            logger.info("\n[2/6] Preprocessing data...")
            self.preprocess_data()
            
            # 3. Train models
            logger.info("\n[3/6] Training models...")
            self.train_models()
            
            # 4. Evaluate models
            logger.info("\n[4/6] Evaluating models...")
            self.evaluate_models()
            
            # 5. Explain best model
            logger.info("\n[5/6] Explaining best model...")
            best_model = self._find_best_model()
            self.explain_models(best_model)
            
            # 6. Save models
            if save_models:
                logger.info("\n[6/6] Saving models...")
                self.save_models()
            else:
                logger.info("\n[6/6] Model saving skipped")
            
            logger.info("\n" + "="*60)
            logger.info("✅ PIPELINE COMPLETED SUCCESSFULLY!")
            logger.info("="*60)
            
            # Print summary
            logger.info("\n📊 SUMMARY:")
            logger.info(f"   Models trained: {len(self.models)}")
            logger.info(f"   Best model: {best_model}")
            if best_model in self.evaluators:
                results = self.evaluators[best_model].results
                logger.info(f"   Best ROC-AUC: {results.get('roc_auc', 0):.4f}")
                logger.info(f"   Best PR-AUC: {results.get('pr_auc', 0):.4f}")
            
            return True
            
        except Exception as e:
            logger.error(f"\n❌ Pipeline failed: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """CLI interface"""
    parser = argparse.ArgumentParser(
        description='Fraud Detection Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train with synthetic data
  python pipeline.py --mode train --save_models
  
  # Train with KaggleHub data
  python pipeline.py --mode train --use_kagglehub --save_models
  
  # Train with custom data
  python pipeline.py --mode train --data path/to/data.csv --save_models
  
  # Predict with loaded model
  python pipeline.py --mode predict --model random_forest --load_models
  
  # Explain model
  python pipeline.py --mode explain --model random_forest --load_models
        """
    )
    
    parser.add_argument('--config', default='config/config.yaml', 
                        help='Config file path')
    parser.add_argument('--data', 
                        help='Data file path (optional)')
    parser.add_argument('--mode', choices=['train', 'predict', 'explain'], default='train',
                        help='Pipeline mode')
    parser.add_argument('--model', default='random_forest',
                        help='Model name for prediction/explanation')
    parser.add_argument('--load_models', action='store_true',
                        help='Load existing models')
    parser.add_argument('--save_models', action='store_true',
                        help='Save trained models')
    parser.add_argument('--use_kagglehub', action='store_true',
                        help='Download data with KaggleHub')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = FraudDetectionPipeline(args.config)
    
    if args.mode == 'train':
        # Training mode
        success = pipeline.run_full_pipeline(
            data_path=args.data,
            save_models=args.save_models,
            use_kagglehub=args.use_kagglehub
        )
        sys.exit(0 if success else 1)
    
    elif args.mode == 'predict':
        # Prediction mode
        if args.load_models:
            pipeline.load_models()
        
        # Demo prediction with synthetic data
        logger.info("Demo prediction başlatılıyor...")
        pipeline.load_data(synthetic=True)
        pipeline.preprocess_data()
        
        # Predict on first 5 test samples
        sample_data = pipeline.X_test.head(5)
        predictions, probabilities = pipeline.predict(sample_data, args.model)
        
        print("\n" + "="*60)
        print("SAMPLE PREDICTIONS")
        print("="*60)
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            label = "FRAUD" if pred == 1 else "Normal"
            print(f"Sample {i+1}: {label} (Probability: {prob:.4f})")
    
    elif args.mode == 'explain':
        # Explanation mode
        if args.load_models:
            pipeline.load_models()
        
        # Load data for explanation
        pipeline.load_data(synthetic=True)
        pipeline.preprocess_data()
        
        # Explain model
        explainer, importance = pipeline.explain_models(args.model)
        
        if importance is not None:
            print("\n" + "="*60)
            print("FEATURE IMPORTANCE")
            print("="*60)
            print("Top 10 features:")
            sorted_importance = sorted(
                importance.importances_mean.items() if hasattr(importance, 'importances_mean') else {},
                key=lambda x: x[1],
                reverse=True
            )[:10]
            for i, (idx, score) in enumerate(sorted_importance, 1):
                feat_name = pipeline.X_train_processed.columns[idx] if isinstance(idx, int) else idx
                print(f"{i:2d}. {feat_name}: {score:.4f}")


if __name__ == "__main__":
    main()            