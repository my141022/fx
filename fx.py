# import yfinance as yf
# import os

# # 通貨ペアを指定 (例: USD/JPY)
# symbol = "USDJPY=X"

# # データ取得
# try:
#     # 明示的な期間を指定して1時間データを取得
#     fx_data = yf.download(symbol, start="2023-01-02", end="2023-12-30", interval="1h")
#     fx_data['Datetime'] = fx_data.index  # 日時を列として追加

#     # 日時をエポック秒に変換
#     fx_data['Datetime'] = fx_data['Datetime'].astype('int64') // 10**9  # エポック秒に変換

#     # 結果を表示
#     print(fx_data)
    
#     # 既存のファイルに追記する前にファイルが存在するか確認
#     # file_path = "fx_data.csv"
    
#     # if os.path.exists(file_path):
#     #     # ファイルが存在する場合は追記モードで保存
#     #     fx_data.to_csv(file_path, mode='a', header=False, index=False)
#     #     print("データを既存のファイルに追加しました。")
#     # else:
#     #     # ファイルが存在しない場合は新しく保存
#     #     fx_data.to_csv(file_path, index=False)
#     #     print("データを新しくfx_data.csvに保存しました。")

# except Exception as e:
#     print(f"データ取得に失敗しました: {e}")

# import yfinance as yf
# import os

# # 通貨ペアを指定 (例: USD/JPY)
# symbol = "USDJPY=X"

# # データ取得
# try:
#     # 1分足データを過去7日間分取得
#     fx_data = yf.download(symbol, start="2024-12-22", end="2024-12-30", interval="1m")
#     fx_data['Datetime'] = fx_data.index  # 日時を列として追加

#     # 日時をエポック秒に変換
#     fx_data['Datetime'] = fx_data['Datetime'].astype('int64') // 10**9  # エポック秒に変換

#     # 結果を表示
#     print(fx_data)
    
#     # 既存のファイルに追記する前にファイルが存在するか確認
#     file_path = "fx_data2.csv"
    
#     if os.path.exists(file_path):
#         # ファイルが存在する場合は追記モードで保存
#         fx_data.to_csv(file_path, mode='a', header=False, index=False)
#         print("データを既存のファイルに追加しました。")
#     else:
#         # ファイルが存在しない場合は新しく保存
#         fx_data.to_csv(file_path, index=False)
#         print("データを新しくfx_data.csvに保存しました。")

# except Exception as e:
#     print(f"データ取得に失敗しました: {e}")
    
    
# exit()



# import yfinance as yf
# import time

# # 通貨ペアを指定 (例: USD/JPY)
# symbol = "USDJPY=X"

# # リアルタイムでデータを取得し続ける
# while True:
#     try:
#         # 最新の1分間隔のデータを取得
#         fx_data = yf.download(symbol, period="1d", interval="1m")  # 1分ごとのデータを取得
#         fx_data['Datetime'] = fx_data.index  # 日時を列として追加

#         # 必要なカラムを表示
#         print(fx_data[['Datetime', 'Open', 'High', 'Low', 'Close', 'Volume']].tail(1))  # 最新のデータのみ表示
#     except Exception as e:
#         print(f"データ取得に失敗しました: {e}")

#     # 60秒待機してから再度データを取得
#     time.sleep(1)


import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader

best_loss = float('inf') 
# CSVファイルの読み込み（ヘッダーなし）
data = pd.read_csv('fx_data2.csv', header=None)

# 列名を手動で設定
data.columns = ['Datetime', 'Open', 'High', 'Low', 'Close', 'Volume']

# Datetimeを数値に変換
data['Datetime'] = pd.to_datetime(data['Datetime']).astype('int64') // 10**9  # エポック秒

# 標準化
scaler = StandardScaler()
data[['Open', 'High', 'Low', 'Close', 'Volume', 'Datetime']] = scaler.fit_transform(data[['Open', 'High', 'Low', 'Close', 'Volume', 'Datetime']])


# 最後の2000個をテストデータとして分ける
train_data = data[:-1000]
test_data = data[-1000:]

# FXDatasetクラスの修正
class FXDataset(Dataset):
    def __init__(self, data, sequence_length=10):
        self.data = data
        self.sequence_length = sequence_length
        
    def __len__(self):
        return len(self.data) - self.sequence_length * 2

    def __getitem__(self, idx):
        # 10個を入力データとして取り出し
        input_data = self.data.iloc[idx:idx + self.sequence_length]
        # 次の10個を出力データとして取り出し
        target_data = self.data.iloc[idx + self.sequence_length:idx + 2 * self.sequence_length]
        
        # 入力データを (sequence_length, 1, feature_size) の形に変換
        input_data = torch.tensor(input_data.values, dtype=torch.float32).unsqueeze(1)
        # 出力データも同様に (sequence_length, 1, feature_size)
        target_data = torch.tensor(target_data.values, dtype=torch.float32).unsqueeze(1)

        return input_data, target_data


# 学習データセットとテストデータセットの作成
train_dataset = FXDataset(train_data)
test_dataset = FXDataset(test_data)

# DataLoaderの作成
train_dataloader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)


# Transformerモデルの定義（MLPを追加）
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


# モデルの初期化
model = TransformerModel(input_size=6, hidden_size=512, num_layers=8, forecast_length=10)

# ロス関数と最適化アルゴリズムの設定
criterion = torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

# 学習ループ# 学習ループ
epochs = 50
for epoch in range(epochs):
    model.train()
    epoch_loss = 0
    for inputs, targets in train_dataloader:
        
        
        # 次元を調整（4次元 -> 3次元）
        inputs = inputs.squeeze(-2)  # 4次元から3次元に変換
        targets = targets.squeeze(-2)  # 4次元から3次元に変換

        # 次元が (batch_size, seq_len, feature_size) になっていることを確認
        if inputs.dim() == 3:
            inputs = inputs.permute(1, 0, 2)  # (seq_len, batch_size, feature_size)
            targets = targets.permute(1, 0, 2)  # (seq_len, batch_size, feature_size)
        else:
            print(f"Unexpected dimensions for inputs/targets: {inputs.shape}")

        # 勾配の初期化
        optimizer.zero_grad()

        # モデルの出力
        outputs = model(inputs)  # 出力形状は (seq_len, batch_size, 6)

        # 予測値とターゲットの形状を一致させる
        targets_last = targets[-1, :, :]  # targetsの最後のタイムステップを取り出す

        # ロス計算
        loss = criterion(outputs[-1, :, :], targets_last)  # 最後のタイムステップの予測値とターゲット値を比較
        epoch_loss += loss.item()

        # バックプロパゲーション
        loss.backward()
        optimizer.step()

    # エポックごとの損失を表示
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss/len(train_dataloader)}")

    # テストデータでの損失計算
    model.eval()  # 評価モードに切り替え
    with torch.no_grad():  # 勾配計算を無効化
        test_loss = 0
        for inputs, targets in test_dataloader:
            inputs = inputs.squeeze(-2)  # 4次元から3次元に変換
            targets = targets.squeeze(-2)  # 4次元から3次元に変換

            # 次元が (batch_size, seq_len, feature_size) になっていることを確認
            if inputs.dim() == 3:
                inputs = inputs.permute(1, 0, 2)  # (seq_len, batch_size, feature_size)
                targets = targets.permute(1, 0, 2)  # (seq_len, batch_size, feature_size)
            else:
                print(f"Unexpected dimensions for inputs/targets: {inputs.shape}")
            # 入力とターゲットの処理（前述のコードを参照）

            # モデルの出力
            outputs = model(inputs)

            # 損失計算
            loss = criterion(outputs[-1, :, :], targets[-1, :, :])
            test_loss += loss.item()

        print(f"Test Loss after epoch {epoch+1}: {test_loss/len(test_dataloader)}")

    # 最良のモデルを保存
    if test_loss/len(test_dataloader) < best_loss:
        best_loss = test_loss/len(test_dataloader)
        # モデルの状態（state_dict）を保存
        torch.save(model.state_dict(), 'best_model2.pth')
        print(f"Saved best model at epoch {epoch+1} with loss {best_loss}")