# 导入必要的库
import torch  # PyTorch 用于深度学习
import torch.nn as nn  # 神经网络模块
import torch.optim as optim  # 优化器
from torch.utils.data import DataLoader, TensorDataset  # 数据加载器
import numpy as np  # 数值计算
import pandas as pd  # 数据处理
import os  # 文件操作
from datetime import datetime  # 时间戳
import joblib  # 保存/加载对象
# 可切换的目标输出列，修改此处即可切换为 Fermentation_Time/Temperature/pH_Level/Gravity 
Y_PARAM = 'Gravity'

# 数据预处理
def load_train_data_0(train_dir):
    X_list = []
    y_list = []
    for file in sorted(os.listdir(train_dir)):
        if file.endswith('.csv'):
            df = pd.read_csv(os.path.join(train_dir, file))
            X = df[['Alcohol_Content', 'Bitterness', 'Color']].values.astype(np.float32)
            y = df[Y_PARAM].values.astype(np.float32).reshape(-1, 1)
            X_list.append(X)
            y_list.append(y)
    X_train = np.vstack(X_list)
    y_train = np.vstack(y_list)
    return X_train, y_train

# 数据预处理模块：加载训练数据并分别归一化每个参数
def load_train_data(train_dir):
    # 初始化列表存储特征和标签
    X_list = []
    y_list = []
    # 遍历训练目录中的CSV文件
    for file in sorted(os.listdir(train_dir)):
        if file.endswith('.csv'):
            # 读取CSV文件
            df = pd.read_csv(os.path.join(train_dir, file))
            # 提取特征列（输入）
            X = df[['Alcohol_Content', 'Bitterness', 'Color']].values.astype(np.float32)
            # 提取标签列（输出）
            y = df[Y_PARAM].values.astype(np.float32).reshape(-1, 1)
            # 添加到列表
            X_list.append(X)
            y_list.append(y)
    # 垂直堆叠所有数据
    X_train = np.vstack(X_list)
    y_train = np.vstack(y_list)
    # print(X_train)
    # print(y_train)
    # 分别归一化每个参数（限制在0-1之间）
    # 保存归一化前的原始值（便于对比）
    orig_X = X_train.copy()
    orig_y = y_train.copy()

    from sklearn.preprocessing import MinMaxScaler
    # scaler_alcohol = MinMaxScaler()
    # scaler_bitterness = MinMaxScaler()
    # scaler_color = MinMaxScaler()
    scaler_y = MinMaxScaler()

    # 对每个参数单独归一化
    # X_train[:, 0] = scaler_alcohol.fit_transform(X_train[:, 0].reshape(-1, 1)).flatten()  # Alcohol_Content
    # X_train[:, 1] = scaler_bitterness.fit_transform(X_train[:, 1].reshape(-1, 1)).flatten()  # Bitterness
    # X_train[:, 2] = scaler_color.fit_transform(X_train[:, 2].reshape(-1, 1)).flatten()  # Color

    scaler_X = MinMaxScaler()
    X_train = scaler_X.fit_transform(X_train)  # 自动对每列独立归一化
    
    # 对 y 进行归一化
    y_train_scaled = scaler_y.fit_transform(y_train)

    # 生成对比表格并保存（打印前10行）
    preview_df = pd.DataFrame({
        'orig_alcohol': orig_X[:, 0],
        'scaled_alcohol': X_train[:, 0],
        'orig_bitterness': orig_X[:, 1],
        'scaled_bitterness': X_train[:, 1],
        'orig_color': orig_X[:, 2],
        'scaled_color': X_train[:, 2],
        'orig_y': orig_y.flatten(),
        'scaled_y': y_train_scaled.flatten(),
        'y_column': Y_PARAM
    })
    print("Normalization preview (first 10 rows):")
    print(preview_df.head(10))
    os.makedirs('result', exist_ok=True)
    preview_csv = os.path.join('result', 'normalization_preview.csv')
    try:
        preview_df.head(500).to_csv(preview_csv, index=False)
        print(f'Normalization preview saved to {preview_csv}')
    except PermissionError as e:
        print(f'Warning: 无法写入 {preview_csv}（权限被拒绝），已跳过保存预览。详细错误：{e}')

    # 保存scaler
    # joblib.dump(scaler_alcohol, 'output/scaler_alcohol.pkl')
    # joblib.dump(scaler_bitterness, 'output/scaler_bitterness.pkl')
    # joblib.dump(scaler_color, 'output/scaler_color.pkl')
    joblib.dump(scaler_X, 'model/scaler_X.pkl')
    joblib.dump(scaler_y, 'model/scaler_y.pkl')
    return X_train, y_train_scaled

# MLP 模型模块：定义神经网络结构
class MLP(nn.Module):
    def __init__(self, input_size=3, output_size=1):
        super(MLP, self).__init__()
        # 定义网络层：输入层 -> 三层隐藏层 -> 输出层
    #     self.layers = nn.Sequential(
    #         nn.Linear(input_size, 30),  # 输入层到第一隐藏层
    #         # nn.ReLU(),  # 激活函数
    #         nn.Dropout(0.2),  # Dropout防止过拟合
    #         nn.Linear(30, 250),  # 第一隐藏层到第二隐藏层
    #         # nn.ReLU(),  # 激活函数
    #         nn.Dropout(0.2),  # Dropout
    #         nn.Linear(250, 30),  # 第二隐藏层到第三隐藏层
    #         nn.ReLU(),  # 激活函数
    #           nn.Linear(30, output_size)  # 第三隐藏层到输出层（修正维度，最小化修改）
    #     )
    # def forward(self, x):
    #     # 前向传播
    #     return self.layers(x)
    
        self.hidden_layers = nn.ModuleList()
        self.hidden_layers.append(nn.Linear(input_size, 30))  # 输入层到第一隐藏层
        self.hidden_layers.append(nn.Linear(30, 300))  # 第一隐藏层到第二隐藏层
        self.hidden_layers.append(nn.Linear(300, 1000))  # 第二隐藏层到第三隐藏层
        self.hidden_layers.append(nn.Linear(1000, 3000))  # 第三隐藏层到第四隐藏层
        self.hidden_layers.append(nn.Linear(3000, 1000))  # 第四隐藏层到第五隐藏层
        self.hidden_layers.append(nn.Linear(1000, 300))  # 第五隐藏层到第六隐藏层
        self.hidden_layers.append(nn.Linear(300, 30))  # 第六隐藏层到第七隐藏层
        self.fc_out = nn.Linear(30, output_size)  # 第七隐藏层到输出层
        self.relu = nn.ReLU()

    def forward(self, x):
        for layer in self.hidden_layers:
            x = self.relu(layer(x))
        x = self.fc_out(x)
        return x



# 训练模块：训练MLP模型
def train_model(X_train, y_train, epochs=100, batch_size=32, learning_rate=0.001):
    # 设置设备（GPU或CPU）
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 初始化模型
    model = MLP().to(device)
    # 定义损失函数
    criterion = nn.MSELoss()
    # 定义优化器
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 数据已归一化，直接转换为张量
    X_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_tensor = torch.tensor(y_train, dtype=torch.float32).to(device)
    # 创建数据集和数据加载器
    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 记录loss
    losses = [1.0]  # epoch=0, loss=1
    epochs_list = [0]

    # 训练循环
    for epoch in range(epochs):
        model.train()  # 设置为训练模式
        epoch_loss = 0.0
        for X_batch, y_batch in loader:
            optimizer.zero_grad()  # 清零梯度
            outputs = model(X_batch)  # 前向传播
            loss = criterion(outputs, y_batch)  # 计算损失
            loss.backward()  # 反向传播
            optimizer.step()  # 更新参数
            epoch_loss += loss.item()
        epoch_loss /= len(loader)
        losses.append(epoch_loss)
        epochs_list.append(epoch + 1)
        # 每10个epoch打印损失
        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}')

    # 绘制loss曲线
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_list, losses, marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss over Epochs')
    plt.grid(True)
    # 保存图像
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    plt.savefig(f'result/{timestamp}.png')
    plt.close()

    # 保存模型权重
    torch.save(model.state_dict(), 'model/mlp_model.pth')
    return model

# 测试模块：测试模型并记录结果
def test_model(X_test, y_true, log_dir):
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 初始化模型
    model = MLP().to(device)
    # 加载模型权重
    model.load_state_dict(torch.load('model/mlp_model.pth', weights_only=True))
    model.eval()  # 设置为评估模式

    # 加载 scaler（包括 y 的 scaler 用于反归一化）
    scaler_X = joblib.load('model/scaler_X.pkl')
    scaler_y = joblib.load('model/scaler_y.pkl')

    # 确保 X_test 为 numpy 数组，y_true 展平为 1D
    X_test = np.asarray(X_test, dtype=np.float32)
    y_true = np.asarray(y_true, dtype=np.float32).flatten()
    # y_true = scaler_y.inverse_transform(y_true.reshape(-1, 1)).flatten()

    # 使用训练阶段的 scaler 进行转换（不要重新 fit）
    X_test_scaled = scaler_X.transform(X_test)

    # 转换为张量并预测
    X_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)
    with torch.no_grad():
        y_pred_scaled = model(X_tensor).cpu().numpy().flatten()

    # 反归一化预测结果
    # y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()

    y_pred = y_pred_scaled
    # 计算误差与 MSE
    errors = y_pred - y_true
    mse = np.mean(errors**2)

    # 生成时间戳并写入单一测试日志
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    log_file = f'{log_dir}/{timestamp}-test-{Y_PARAM}.txt'
    with open(log_file, 'w') as f:
        f.write(f'MSE: {mse:.4f}\n')
        f.write('Predictions vs True:\n')
        for i in range(len(y_pred)):
            f.write(f'{y_pred[i]:.2f} vs {y_true[i]:.2f}, Error: {errors[i]:.2f}\n')

# 主程序模块：执行数据加载、训练、测试
if __name__ == '__main__':
    # 定义目录路径
    # 根据 `Y_PARAM` 设置训练/测试子目录，修改上方 `Y_PARAM` 即可切换目标参数
    train_dir = os.path.join('train', Y_PARAM)
    test_dir = os.path.join('test', Y_PARAM)
    log_dir = 'result'
    output_dir = 'model'

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # 加载并归一化训练数据
    X_all, y_all = load_train_data(train_dir)
    # 按 10:1 比例划分训练集与测试集（test_size = 1/11）
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, test_size=500,  train_size=4500, random_state=42)

    # 训练模型（使用划分后的训练集）
    model = train_model(X_train, y_train)
    # 测试模型（使用划分后的测试集）
    test_model(X_test, y_test, log_dir)
