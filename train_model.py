# train_model.py
"""
Train baby cry emotion classifier
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class BabyCryModelTrainer:
    """
    Complete training pipeline for baby cry classification
    """
    
    def __init__(self, dataset_path='./data/baby_cry_features.csv'):
        self.dataset_path = dataset_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.best_model = None
        self.feature_names = None
        
    def load_data(self, label_column=None):
        print("📥 Loading dataset...")
        self.df = pd.read_csv(self.dataset_path)
        print(f"✅ Loaded {self.df.shape[0]} samples with {self.df.shape[1]} columns")

        if label_column is None:
            possible_labels = ['label', 'class', 'emotion', 'category', 'target']
            for col in possible_labels:
                if col in self.df.columns:
                    label_column = col
                    break
            if label_column is None:
                label_column = self.df.columns[-1]

        print(f"🏷️  Label column: '{label_column}'")

        X = self.df.drop(label_column, axis=1)
        y = self.df[label_column]
        
        # print(f"🏷️  Label column: '{label_column}'")
        
        # # Separate features and labels
        # X, y = self.load_data(label_column='Cry_Reason')

        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Check for non-numeric columns
        non_numeric = X.select_dtypes(exclude=[np.number]).columns
        if len(non_numeric) > 0:
            print(f"⚠️  Removing non-numeric columns: {non_numeric.tolist()}")
            X = X.select_dtypes(include=[np.number])
            self.feature_names = X.columns.tolist()
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        print(f"\n📊 Class distribution:")
        for i, class_name in enumerate(self.label_encoder.classes_):
            count = sum(y_encoded == i)
            print(f"   {class_name:15} : {count:4} samples ({count/len(y_encoded)*100:.1f}%)")
        
        return X, y_encoded
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """
        Split into train and test sets
        """
        print(f"\n✂️  Splitting data: {int((1-test_size)*100)}% train, {int(test_size*100)}% test")
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state,
            stratify=y  # Maintain class distribution
        )
        
        print(f"✅ Training set: {self.X_train.shape[0]} samples")
        print(f"✅ Testing set: {self.X_test.shape[0]} samples")
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
    
    def train_multiple_models(self):
        """
        Train and compare multiple models
        """
        print("\n" + "="*70)
        print("🤖 TRAINING MULTIPLE MODELS")
        print("="*70)
        
        models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                random_state=42
            ),
            'SVM': SVC(
                kernel='rbf',
                C=10,
                gamma='scale',
                probability=True,
                random_state=42
            ),
            'Neural Network': MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                activation='relu',
                max_iter=500,
                random_state=42,
                early_stopping=True
            )
        }
        
        results = {}
        
        for model_name, model in models.items():
            print(f"\n🔄 Training {model_name}...")
            
            # Train
            model.fit(self.X_train_scaled, self.y_train)
            
            # Evaluate
            train_score = model.score(self.X_train_scaled, self.y_train)
            test_score = model.score(self.X_test_scaled, self.y_test)
            
            # Cross-validation
            cv_scores = cross_val_score(
                model, self.X_train_scaled, self.y_train, 
                cv=5, scoring='accuracy'
            )
            
            results[model_name] = {
                'model': model,
                'train_accuracy': train_score,
                'test_accuracy': test_score,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
            
            print(f"   Training Accuracy:   {train_score:.4f}")
            print(f"   Testing Accuracy:    {test_score:.4f}")
            print(f"   CV Accuracy:         {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        # Select best model
        best_model_name = max(results, key=lambda x: results[x]['test_accuracy'])
        self.best_model = results[best_model_name]['model']
        
        print(f"\n🏆 BEST MODEL: {best_model_name}")
        print(f"   Test Accuracy: {results[best_model_name]['test_accuracy']:.4f}")
        
        return results
    
    def evaluate_best_model(self):
        """
        Detailed evaluation of best model
        """
        print("\n" + "="*70)
        print("📊 DETAILED EVALUATION")
        print("="*70)
        cry_reason_labels = list(self.label_encoder.classes_)

        # Predictions
        y_pred = self.best_model.predict(self.X_test_scaled)
        
        # Classification report
        print("\n📋 Classification Report:")
        print(classification_report(
            self.y_test, y_pred,
            target_names=cry_reason_labels,
            digits=4
        ))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=self.label_encoder.classes_,
            yticklabels=self.label_encoder.classes_
        )
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('./models/confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("\n✅ Confusion matrix saved to: ./models/confusion_matrix.png")
        plt.show()
        
        # Feature importance (if available)
        if hasattr(self.best_model, 'feature_importances_'):
            self.plot_feature_importance()
    
    def plot_feature_importance(self, top_n=20):
        """
        Plot feature importance
        """
        importances = self.best_model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        plt.figure(figsize=(12, 6))
        plt.title(f'Top {top_n} Feature Importances')
        plt.bar(range(top_n), importances[indices])
        plt.xticks(
            range(top_n), 
            [self.feature_names[i] for i in indices],
            rotation=45,
            ha='right'
        )
        plt.ylabel('Importance')
        plt.tight_layout()
        plt.savefig('./models/feature_importance.png', dpi=300, bbox_inches='tight')
        print("✅ Feature importance saved to: ./models/feature_importance.png")
        plt.show()
    
    def save_model(self, model_path='./models/baby_cry_classifier.pkl'):
        """
        Save trained model and preprocessing objects
        """
        print(f"\n💾 Saving model to: {model_path}")
        
        import os
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        # Save everything needed for prediction
        model_package = {
            'model': self.best_model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_names': self.feature_names,
            'classes': self.label_encoder.classes_.tolist()
        }
        
        joblib.dump(model_package, model_path)
        
        print("✅ Model saved successfully!")
        print(f"   Classes: {self.label_encoder.classes_.tolist()}")
        print(f"   Features: {len(self.feature_names)}")
    
    def train_pipeline(self):
        """
        Complete training pipeline
        """
        print("""
        ╔════════════════════════════════════════════════════════╗
        ║        Baby Cry Emotion Classifier Training           ║
        ╚════════════════════════════════════════════════════════╝
        """)
        
        # Load data
        X, y = self.load_data(label_column='Cry_Reason')
        
        # Split data
        self.split_data(X, y)
        
        # Train models
        results = self.train_multiple_models()
        
        # Evaluate
        self.evaluate_best_model()
        
        # Save
        self.save_model()
        
        print("\n" + "="*70)
        print("✅ TRAINING COMPLETE!")
        print("="*70)
        print("\nNext steps:")
        print("1. Model saved to: ./models/baby_cry_classifier.pkl")
        print("2. Use predict_video.py to test on live videos")
        print("="*70)

def main():
    trainer = BabyCryModelTrainer('./data/baby_cry_features.csv')
    trainer.train_pipeline()

if __name__ == "__main__":
    main()
