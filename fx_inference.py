import torch
import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import mplfinance as mpf
import matplotlib.pyplot as plt
# from torch.utils.data import Dataset, DataLoader

class TransformerModel(torch.nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, forecast_length):
        super(TransformerModel, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.forecast_length = forecast_length
        
        # エンコーダ層
        self.encoder = torch.nn.TransformerEncoderLayer(d_model=input_size, nhead=6)
        self.transformer_encoder = torch.nn.TransformerEncoder(self.encoder, num_layers=num_layers)
        
        # MLP層
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(input_size, 128),  # 入力サイズから128次元に変換
            torch.nn.ReLU(),
            torch.nn.Linear(128, 64),  # 128次元から64次元に変換
            torch.nn.ReLU(),
            torch.nn.Linear(64, 6)  # 最終的に6次元に変換
        )
    
    def forward(self, x):
        # エンコーダ
        x = self.transformer_encoder(x)
        # 出力シーケンス全体を得る
        x = self.mlp(x)  # 出力は (sequence_length, batch_size, 6)
        
        return x

# モデルのロード
model_path = "best_model2.pth"
model = TransformerModel(input_size=6, hidden_size=512, num_layers=8, forecast_length=10)
model.load_state_dict(torch.load(model_path))
device = 'cpu'
# 保存されたモデルをロード
model.eval()  # 推論モードに切り替え

# 通貨ペアを指定 (例: USD/JPY)
symbol = "USDJPY=X"

# 最新の10個のデータを取得

fx_data = yf.download(symbol, period="1d", interval="1m")
fx_data['Datetime'] = fx_data.index  # 日時を列として追加

# Datetimeを数値に変換（エポック秒）
fx_data['Datetime'] = pd.to_datetime(fx_data['Datetime']).astype('int64') // 10**9  # エポック秒

# 最新の10個のデータを取得

latest_data = fx_data[['Datetime', 'Open', 'High', 'Low', 'Close', 'Volume']].tail(10)
# print(latest_data[['Open', 'High', 'Low', 'Close']].dtypes)

latest_data[['Open', 'High', 'Low', 'Close']].plot.box(figsize=(10, 6))
plt.title('Boxplot for Open, High, Low, Close')
plt.ylabel('Price')
plt.show()
# print(latest_data)
# 標準化
scaler = StandardScaler()
latest_data[['Open', 'High', 'Low', 'Close', 'Volume', 'Datetime']] = scaler.fit_transform(latest_data[['Open', 'High', 'Low', 'Close', 'Volume', 'Datetime']])

input_array = latest_data.values

# NumPy 配列を Tensor に変換
input_data = torch.tensor(input_array, dtype=torch.float32).to(device)

# 必要に応じてバッチ次元を追加 (例: [10, 6] -> [1, 10, 6])
input_data = input_data.unsqueeze(0)

# 推論
with torch.no_grad():
    predictions = model(input_data)
    original_data = scaler.inverse_transform(predictions[0])


# 結果を表示
print("モデルの予測:", original_data)
