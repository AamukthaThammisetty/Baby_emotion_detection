import joblib
import pandas as pd

from extract_feature import AudioFeatureExtractor

class BabyEmotionAudioPredictor:
    """Predict emotions directly from audio files"""

    def __init__(self, model_path='./models/baby_cry_classifier-2.pkl'):
        print("📦 Loading model...")
        self.model_package = joblib.load(model_path)
        self.model = self.model_package['model']
        self.scaler = self.model_package['scaler']
        self.label_encoder = self.model_package['label_encoder']
        self.feature_names = self.model_package['feature_names']
        self.classes = self.model_package['classes']
        self.extractor = AudioFeatureExtractor()
        print("✅ Model loaded successfully!")
        print(f"Classes: {self.classes}")

    def predict_audio(self, audio_path):
        """Extract features and predict emotion"""
        features_df = self.extractor.process_audio(audio_path, hop_duration=1.0)
        if features_df is None or features_df.empty:
            print("❌ Could not extract audio features.")
            return

        print(f"✅ Extracted {len(features_df)} feature windows.")

        all_predictions = []
        for _, row in features_df.iterrows():
            features_dict = row.drop('timestamp').to_dict()
            result = self.predict_from_features(features_dict)
            all_predictions.append({
                'timestamp': row['timestamp'],
                'emotion': result['emotion'],
                'confidence': result['confidence']
            })

        self._print_summary(all_predictions)
        return all_predictions

    def predict_from_features(self, features_dict):
        """Predict emotion from feature dict"""
        df = pd.DataFrame([features_dict])
        df = df.reindex(columns=self.feature_names, fill_value=0)
        features_scaled = self.scaler.transform(df)
        prediction = self.model.predict(features_scaled)
        probabilities = self.model.predict_proba(features_scaled)[0]
        emotion_idx = prediction[0]
        emotion = self.classes[emotion_idx]
        confidence = probabilities[emotion_idx]
        return {'emotion': emotion, 'confidence': confidence}

    def _print_summary(self, predictions):
        """Print summary results"""
        print("\n" + "=" * 70)
        print("📊 PREDICTION SUMMARY")
        print("=" * 70)
        if not predictions:
            print("No predictions made.")
            return
        df = pd.DataFrame(predictions)
        emotion_counts = df['emotion'].value_counts()
        for emotion, count in emotion_counts.items():
            perc = count / len(df) * 100
            print(f" {emotion:15} : {count:4} ({perc:5.1f}%)")
        avg_conf = df['confidence'].mean()
        print(f"\n📈 Average confidence: {avg_conf:.2%}")
        print("=" * 70)


if __name__ == "__main__":
    predictor = BabyEmotionAudioPredictor()
    predictor.predict_audio("belly_pain.wav")
