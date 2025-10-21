"""
Deep learning models for fuel consumption prediction using GPU acceleration.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Any
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Check if CUDA is available
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")


class FuelConsumptionLSTM(nn.Module):
    """
    LSTM-based model for sequential fuel consumption prediction.
    Captures temporal patterns in speed and acceleration.
    """
    
    def __init__(self, input_size: int, hidden_size: int = 128, num_layers: int = 3, 
                 dropout: float = 0.2, bidirectional: bool = True):
        super(FuelConsumptionLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Calculate LSTM output size
        lstm_output_size = hidden_size * (2 if bidirectional else 1)
        
        # Dense layers
        self.fc_layers = nn.Sequential(
            nn.Linear(lstm_output_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Use the last output from LSTM
        last_output = lstm_out[:, -1, :]  # (batch_size, lstm_output_size)
        
        # Pass through dense layers
        output = self.fc_layers(last_output)
        return output


class FuelConsumptionCNN(nn.Module):
    """
    CNN-based model for fuel consumption prediction.
    Treats time series as 1D signals and applies convolutions.
    """
    
    def __init__(self, input_size: int, sequence_length: int = 10):
        super(FuelConsumptionCNN, self).__init__()
        
        # Reshape input to (batch_size, 1, sequence_length, input_size)
        self.conv_layers = nn.Sequential(
            # First conv block
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # Second conv block
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # Third conv block
            nn.Conv2d(64, 128, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # Calculate flattened size
        self.flattened_size = 128
        
        # Dense layers
        self.fc_layers = nn.Sequential(
            nn.Linear(self.flattened_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        batch_size = x.size(0)
        
        # Reshape to (batch_size, 1, sequence_length, input_size)
        x = x.unsqueeze(1)
        
        # Apply convolutions
        x = self.conv_layers(x)
        
        # Flatten
        x = x.view(batch_size, -1)
        
        # Dense layers
        output = self.fc_layers(x)
        return output


class FuelConsumptionTransformer(nn.Module):
    """
    Transformer-based model for fuel consumption prediction.
    Uses self-attention to capture complex temporal dependencies.
    """
    
    def __init__(self, input_size: int, d_model: int = 128, nhead: int = 8, 
                 num_layers: int = 4, dropout: float = 0.1):
        super(FuelConsumptionTransformer, self).__init__()
        
        self.d_model = d_model
        
        # Input projection
        self.input_projection = nn.Linear(input_size, d_model)
        
        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1000, d_model))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=512,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output layers
        self.output_layers = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        seq_len = x.size(1)
        
        # Project input
        x = self.input_projection(x)  # (batch_size, seq_len, d_model)
        
        # Add positional encoding
        x = x + self.pos_encoding[:seq_len].unsqueeze(0)
        
        # Transformer
        x = self.transformer(x)  # (batch_size, seq_len, d_model)
        
        # Use last output
        x = x[:, -1, :]  # (batch_size, d_model)
        
        # Output layers
        output = self.output_layers(x)
        return output


class DeepLearningTrainer:
    """
    Trainer class for deep learning models with GPU acceleration.
    """
    
    def __init__(self, model: nn.Module, learning_rate: float = 0.001, 
                 weight_decay: float = 1e-5):
        self.model = model.to(DEVICE)
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.criterion = nn.MSELoss()
        self.scaler = StandardScaler()
        
    def prepare_data(self, X: np.ndarray, y: np.ndarray, sequence_length: int = 10, 
                    test_size: float = 0.2, random_state: int = 42) -> Tuple[DataLoader, DataLoader]:
        """
        Prepare data for training with sequence creation.
        """
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Create sequences
        X_seq, y_seq = self._create_sequences(X_scaled, y, sequence_length)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_seq, y_seq, test_size=test_size, random_state=random_state
        )
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train).to(DEVICE)
        y_train_tensor = torch.FloatTensor(y_train).to(DEVICE)
        X_test_tensor = torch.FloatTensor(X_test).to(DEVICE)
        y_test_tensor = torch.FloatTensor(y_test).to(DEVICE)
        
        # Create data loaders
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
        
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
        
        return train_loader, test_loader
    
    def _create_sequences(self, X: np.ndarray, y: np.ndarray, 
                         sequence_length: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for time series prediction.
        """
        X_seq, y_seq = [], []
        
        for i in range(sequence_length, len(X)):
            X_seq.append(X[i-sequence_length:i])
            y_seq.append(y[i])
            
        return np.array(X_seq), np.array(y_seq)
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """
        Train for one epoch.
        """
        self.model.train()
        total_loss = 0
        
        for batch_X, batch_y in train_loader:
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(batch_X)
            loss = self.criterion(outputs.squeeze(), batch_y)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
        return total_loss / len(train_loader)
    
    def evaluate(self, test_loader: DataLoader) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Evaluate the model.
        """
        self.model.eval()
        total_loss = 0
        predictions = []
        targets = []
        
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                outputs = self.model(batch_X)
                loss = self.criterion(outputs.squeeze(), batch_y)
                total_loss += loss.item()
                
                predictions.extend(outputs.squeeze().cpu().numpy())
                targets.extend(batch_y.cpu().numpy())
        
        return total_loss / len(test_loader), np.array(predictions), np.array(targets)
    
    def train(self, train_loader: DataLoader, test_loader: DataLoader, 
              epochs: int = 100, patience: int = 10) -> Dict[str, Any]:
        """
        Train the model with early stopping.
        """
        best_loss = float('inf')
        patience_counter = 0
        train_losses = []
        val_losses = []
        
        for epoch in range(epochs):
            # Train
            train_loss = self.train_epoch(train_loader)
            train_losses.append(train_loss)
            
            # Validate
            val_loss, _, _ = self.evaluate(test_loader)
            val_losses.append(val_loss)
            
            # Early stopping
            if val_loss < best_loss:
                best_loss = val_loss
                patience_counter = 0
                # Save best model
                torch.save(self.model.state_dict(), 'best_model.pth')
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
                
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
        
        # Load best model
        self.model.load_state_dict(torch.load('best_model.pth'))
        
        return {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'best_val_loss': best_loss
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        """
        self.model.eval()
        X_scaled = self.scaler.transform(X)
        
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_scaled).to(DEVICE)
            predictions = self.model(X_tensor)
            return predictions.squeeze().cpu().numpy()


def create_advanced_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create advanced features for deep learning models.
    """
    df = df.copy()
    
    # Speed-based features
    df['speed_squared'] = df['speed_kmh'] ** 2
    df['speed_cubed'] = df['speed_kmh'] ** 3
    df['log_speed'] = np.log1p(df['speed_kmh'])
    
    # Acceleration features
    df['accel_abs'] = np.abs(df['accel_ms2'])
    df['accel_squared'] = df['accel_ms2'] ** 2
    df['accel_positive'] = np.maximum(0, df['accel_ms2'])
    df['accel_negative'] = np.minimum(0, df['accel_ms2'])
    
    # Jerk features
    df['jerk_abs'] = np.abs(df['jerk_ms3'])
    df['jerk_squared'] = df['jerk_ms3'] ** 2
    
    # Rolling statistics (window features)
    for window in [5, 10, 20]:
        df[f'speed_mean_{window}'] = df['speed_kmh'].rolling(window=window, min_periods=1).mean()
        df[f'speed_std_{window}'] = df['speed_kmh'].rolling(window=window, min_periods=1).std()
        df[f'speed_max_{window}'] = df['speed_kmh'].rolling(window=window, min_periods=1).max()
        df[f'speed_min_{window}'] = df['speed_kmh'].rolling(window=window, min_periods=1).min()
        
        df[f'accel_mean_{window}'] = df['accel_ms2'].rolling(window=window, min_periods=1).mean()
        df[f'accel_std_{window}'] = df['accel_ms2'].rolling(window=window, min_periods=1).std()
    
    # Time-based features
    if 'time' in df.columns:
        df['hour'] = df['time'].dt.hour
        df['day_of_week'] = df['time'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        # Cyclical encoding for time features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    return df