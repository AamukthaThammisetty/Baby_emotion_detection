"""
Extract audio features from audio file (FIXED - matches training dataset format)
"""
import librosa
import numpy as np
import pandas as pd
import os

class AudioFeatureExtractor:
    """
    Extract same features as training dataset - EXACTLY matching format
    """

    def __init__(self, sample_rate=16000, segment_duration=3.0):
        self.sample_rate = sample_rate
        self.segment_duration = segment_duration

    def load_audio(self, audio_path):
        """Load audio file"""
        print(f"🎵 Loading audio from: {audio_path}")

        if not os.path.exists(audio_path):
            print(f"❌ File not found: {audio_path}")
            return None, None

        try:
            audio_data, sr = librosa.load(audio_path, sr=self.sample_rate)
            duration = len(audio_data) / sr
            print(f"✅ Audio loaded: {duration:.1f} seconds, sample rate: {sr}")
            return audio_data, sr
        except Exception as e:
            print(f"❌ Error loading audio: {e}")
            return None, None

    def extract_features_from_segment(self, audio_segment):
        """
        Extract ALL features EXACTLY matching training format
        """
        try:
            # Basic features (7 features)
            amplitude = np.mean(np.abs(audio_segment))
            rms_mean = np.mean(librosa.feature.rms(y=audio_segment))
            zcr_mean = np.mean(librosa.feature.zero_crossing_rate(audio_segment))
            stft_mean = np.mean(np.abs(librosa.stft(audio_segment)))
            
            # Spectral features
            s_band = np.mean(librosa.feature.spectral_bandwidth(y=audio_segment, sr=self.sample_rate))
            s_centroid = np.mean(librosa.feature.spectral_centroid(y=audio_segment, sr=self.sample_rate))
            s_contrast = np.mean(librosa.feature.spectral_contrast(y=audio_segment, sr=self.sample_rate, fmin=50))
            
            # MFCCs (13 features)
            mfccs = librosa.feature.mfcc(y=audio_segment, sr=self.sample_rate, n_mfcc=13)
            mfcc_means = np.mean(mfccs, axis=1)  # 13 values
            
            # Deltas (13 features)
            delta_mfcc = librosa.feature.delta(mfccs)
            delta_means = np.mean(delta_mfcc, axis=1)  # 13 values
            
            # Delta2 (13 features) - THIS WAS MISSING!
            delta2_mfcc = librosa.feature.delta(mfccs, order=2)
            delta2_means = np.mean(delta2_mfcc, axis=1)  # 13 values
            
            # Combine in exact order: 7 + 13 + 13 + 13 = 46 features
            feature_vector = [amplitude, rms_mean, zcr_mean, stft_mean,
                            s_band, s_centroid, s_contrast] + \
                           list(mfcc_means) + \
                           list(delta_means) + \
                           list(delta2_means)
            
            return feature_vector

        except Exception as e:
            print(f"❌ Error extracting features: {e}")
            return None

    def process_audio(self, audio_path, hop_duration=1.0):
        """
        Process entire audio file and extract features for each segment
        Returns: DataFrame with features matching training format
        """
        print(f"\n🎧 Processing audio file: {audio_path}")

        # Load audio
        audio_data, sr = self.load_audio(audio_path)
        if audio_data is None:
            return None

        # Segment setup
        segment_samples = int(self.segment_duration * sr)
        hop_samples = int(hop_duration * sr)

        all_features = []
        timestamps = []

        print(f"🔄 Extracting features from {len(audio_data)/sr:.1f}s audio...")
        print(f"   Segment duration: {self.segment_duration}s")
        print(f"   Hop duration: {hop_duration}s")

        for i in range(0, len(audio_data) - segment_samples + 1, hop_samples):
            segment = audio_data[i:i + segment_samples]
            timestamp = i / sr

            features = self.extract_features_from_segment(segment)

            if features is not None:
                all_features.append(features)
                timestamps.append(timestamp)

        # Create DataFrame with EXACT column names from training
        columns = ["Amplitude", "RMS_Mean", "ZCR_Mean", "STFT_Mean",
                   "SBAN_Mean", "SC_Mean", "SCON_Mean"] + \
                  [f"MFCC{i}" for i in range(1, 14)] + \
                  [f"delMFCC{i}" for i in range(1, 14)] + \
                  [f"del2MFCC{i}" for i in range(1, 14)]
        
        df = pd.DataFrame(all_features, columns=columns)
        df.insert(0, 'timestamp', timestamps)

        print(f"\n✅ Feature extraction complete!")
        print(f"   Total segments: {len(df)}")
        print(f"   Features per segment: {len(df.columns)-1}")
        print(f"   Feature shape: {df.iloc[:, 1:].shape}")

        return df

    def get_feature_array(self, audio_path, hop_duration=1.0):
        """
        Get features as numpy array (without timestamp column)
        """
        df = self.process_audio(audio_path, hop_duration)
        if df is None:
            return None
        
        # Return only feature columns (exclude timestamp)
        return df.iloc[:, 1:].values
