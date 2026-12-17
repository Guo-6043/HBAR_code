import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class AttentionModule(nn.Module):
    """
    注意力机制模块
    用于增强LSTM对栅格地图关键区域的理解能力
    """
    def __init__(self, hidden_dim):
        super(AttentionModule, self).__init__()
        self.hidden_dim = hidden_dim
        
        # 注意力权重计算层
        self.attention = nn.Linear(hidden_dim, 1)
        
    def forward(self, lstm_outputs):
        """
        Args:
            lstm_outputs: LSTM的输出 (batch_size, seq_len, hidden_dim)
        Returns:
            context_vector: 加权后的上下文向量 (batch_size, hidden_dim)
            attention_weights: 注意力权重 (batch_size, seq_len)
        """
        # 计算注意力分数
        attention_scores = self.attention(lstm_outputs)  # (batch_size, seq_len, 1)
        attention_weights = F.softmax(attention_scores.squeeze(-1), dim=1)  # (batch_size, seq_len)
        
        # 计算加权上下文向量
        context_vector = torch.bmm(attention_weights.unsqueeze(1), lstm_outputs)  # (batch_size, 1, hidden_dim)
        context_vector = context_vector.squeeze(1)  # (batch_size, hidden_dim)
        
        return context_vector, attention_weights

class LSTMWithAttention(nn.Module):
    """
    带注意力机制的LSTM网络
    用于处理栅格地图信息并提取环境特征
    创新点1：LSTM + Attention机制
    """
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, output_dim=64):
        super(LSTMWithAttention, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0
        )
        
        # 注意力模块
        self.attention = AttentionModule(hidden_dim)
        
        # 输出层
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x, hidden=None):
        """
        Args:
            x: 输入序列 (batch_size, seq_len, input_dim) 或 (batch_size, input_dim)
            hidden: 隐藏状态 (可选)
        Returns:
            output: 特征向量 (batch_size, output_dim)
            attention_weights: 注意力权重
        """
        # 如果输入是2D的，添加序列维度
        if len(x.shape) == 2:
            x = x.unsqueeze(1)  # (batch_size, 1, input_dim)
        
        # LSTM前向传播
        if hidden is not None:
            lstm_out, hidden = self.lstm(x, hidden)
        else:
            lstm_out, hidden = self.lstm(x)
        # lstm_out: (batch_size, seq_len, hidden_dim)
        
        # 应用注意力机制
        context_vector, attention_weights = self.attention(lstm_out)
        
        # 通过全连接层得到最终输出
        output = self.fc(context_vector)
        output = F.relu(output)
        
        return output, attention_weights, hidden

class GridMapProcessor(nn.Module):
    """
    栅格地图处理器
    结合CNN和LSTM-Attention来提取空间特征
    """
    def __init__(self, map_height=50, map_width=50, lstm_hidden_dim=128, output_dim=64):
        super(GridMapProcessor, self).__init__()
        
        # CNN层用于提取空间特征
        self.conv1 = nn.Conv2d(1, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        
        # 计算CNN输出的大小
        def conv2d_size_out(size, kernel_size, stride):
            return (size - (kernel_size - 1) - 1) // stride + 1
        
        convw = conv2d_size_out(conv2d_size_out(conv2d_size_out(map_width, 8, 4), 4, 2), 3, 1)
        convh = conv2d_size_out(conv2d_size_out(conv2d_size_out(map_height, 8, 4), 4, 2), 3, 1)
        linear_input_size = convw * convh * 64
        
        # 将CNN特征展平后作为LSTM的输入
        self.feature_dim = linear_input_size
        
        # LSTM with Attention
        self.lstm_attention = LSTMWithAttention(
            input_dim=linear_input_size,
            hidden_dim=lstm_hidden_dim,
            num_layers=2,
            output_dim=output_dim
        )
        
    def forward(self, grid_map, hidden=None):
        """
        Args:
            grid_map: 栅格地图 (batch_size, 1, height, width)
            hidden: LSTM隐藏状态
        Returns:
            features: 提取的特征 (batch_size, output_dim)
            attention_weights: 注意力权重
        """
        # CNN特征提取
        x = F.relu(self.conv1(grid_map))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        
        # 展平
        x = x.view(x.size(0), -1)  # (batch_size, feature_dim)
        
        # LSTM-Attention处理
        features, attention_weights, hidden = self.lstm_attention(x, hidden)
        
        return features, attention_weights, hidden

def create_grid_map(laser_data, robot_pos, goal_pos, map_size=50, resolution=0.2):
    """
    从激光雷达数据创建栅格地图 (Uint8版本)
    
    Args:
        laser_data: 激光雷达距离数据 (environment_dim,)
        robot_pos: 机器人位置 (x, y, theta)
        goal_pos: 目标位置 (x, y)
        map_size: 地图大小（像素）
        resolution: 每个像素代表的实际距离（米）
    Returns:
        grid_map: 栅格地图 (1, map_size, map_size), dtype=uint8
                  0: 障碍物
                  128: 空闲/未知
                  255: 机器人/目标
    """
    # 初始化为 128 (灰色背景)
    grid_map = np.full((map_size, map_size), 128, dtype=np.uint8)
    center = map_size // 2
    
    # 机器人在地图中心 (255 白色)
    grid_map[center, center] = 255
    
    # 标记目标位置 (255 白色)
    goal_x_pixel = int((goal_pos[0] - robot_pos[0]) / resolution) + center
    goal_y_pixel = int((goal_pos[1] - robot_pos[1]) / resolution) + center
    if 0 <= goal_x_pixel < map_size and 0 <= goal_y_pixel < map_size:
        grid_map[goal_y_pixel, goal_x_pixel] = 255
    
    # 根据激光雷达数据标记障碍物
    num_beams = len(laser_data)
    angle_increment = 2 * np.pi / num_beams
    robot_theta = robot_pos[2] if len(robot_pos) > 2 else 0
    
    for i, distance in enumerate(laser_data):
        if distance < 10.0:  # 只标记检测到的障碍物
            angle = -np.pi / 2 + i * angle_increment + robot_theta
            
            # 计算障碍物在地图中的位置
            obs_x = distance * np.cos(angle)
            obs_y = distance * np.sin(angle)
            
            obs_x_pixel = int(obs_x / resolution) + center
            obs_y_pixel = int(obs_y / resolution) + center
            
            if 0 <= obs_x_pixel < map_size and 0 <= obs_y_pixel < map_size:
                grid_map[obs_y_pixel, obs_x_pixel] = 0  # 障碍物标记为 0 (黑色)
    
    return grid_map.reshape(1, map_size, map_size)

# 测试代码
if __name__ == "__main__":
    # 测试LSTM with Attention
    print("Testing LSTM with Attention...")
    lstm_attention = LSTMWithAttention(input_dim=100, hidden_dim=128, output_dim=64)
    test_input = torch.randn(4, 10, 100)  # batch_size=4, seq_len=10, input_dim=100
    output, attention_weights, hidden = lstm_attention(test_input)
    print(f"Output shape: {output.shape}")
    print(f"Attention weights shape: {attention_weights.shape}")
    
    # 测试GridMapProcessor
    print("\nTesting GridMapProcessor...")
    grid_processor = GridMapProcessor(map_height=50, map_width=50, output_dim=64)
    test_map = torch.randn(4, 1, 50, 50)  # batch_size=4, channels=1, height=50, width=50
    features, attn_weights, hidden = grid_processor(test_map)
    print(f"Features shape: {features.shape}")
    print(f"Attention weights shape: {attn_weights.shape}")

