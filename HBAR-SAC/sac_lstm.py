import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
from lstm_attention import GridMapProcessor
import os

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 初始化网络权重
def weights_init_(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight, gain=1)
        torch.nn.init.constant_(m.bias, 0)

class QNetworkWithLSTM(nn.Module):
    """
    集成LSTM-Attention的Q网络
    输入：激光雷达 + LSTM提取的栅格地图特征 + 四维向量 + 动作
    """
    def __init__(self, laser_dim, four_dim, action_dim, hidden_dim=256, 
                 lstm_output_dim=64, map_height=84, map_width=84):
        super(QNetworkWithLSTM, self).__init__()
        
        # LSTM-Attention模块用于处理栅格地图
        self.grid_processor = GridMapProcessor(
            map_height=map_height, 
            map_width=map_width,
            lstm_hidden_dim=128,
            output_dim=lstm_output_dim
        )
        
        # 计算总输入维度
        total_state_dim = laser_dim + lstm_output_dim + four_dim
        
        # Q1 网络
        self.q1_fc1 = nn.Linear(total_state_dim + action_dim, hidden_dim)
        self.q1_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.q1_fc3 = nn.Linear(hidden_dim, 1)
        
        # Q2 网络
        self.q2_fc1 = nn.Linear(total_state_dim + action_dim, hidden_dim)
        self.q2_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.q2_fc3 = nn.Linear(hidden_dim, 1)
        
        self.apply(weights_init_)
        
    def forward(self, laser, grid_map, four_dim, action, lstm_hidden=None):
        """
        Args:
            laser: 激光雷达数据 (batch_size, laser_dim)
            grid_map: 栅格地图 (batch_size, 1, height, width)
            four_dim: 四维向量 (batch_size, 4)
            action: 动作 (batch_size, action_dim)
            lstm_hidden: LSTM隐藏状态
        """
        # 通过LSTM-Attention处理栅格地图
        map_features, attention_weights, lstm_hidden = self.grid_processor(grid_map, lstm_hidden)
        
        # 拼接所有特征
        state = torch.cat([laser, map_features, four_dim], dim=1)
        xu = torch.cat([state, action], dim=1)
        
        # Q1
        x1 = F.relu(self.q1_fc1(xu))
        x1 = F.relu(self.q1_fc2(x1))
        q1 = self.q1_fc3(x1)
        
        # Q2
        x2 = F.relu(self.q2_fc1(xu))
        x2 = F.relu(self.q2_fc2(x2))
        q2 = self.q2_fc3(x2)
        
        return q1, q2, lstm_hidden

class GaussianPolicyWithLSTM(nn.Module):
    """
    集成LSTM-Attention的策略网络
    输入：激光雷达 + LSTM提取的栅格地图特征 + 四维向量
    输出：连续的线速度和角速度
    """
    def __init__(self, laser_dim, four_dim, action_dim, hidden_dim=256, 
                 lstm_output_dim=64, map_height=84, map_width=84):
        super(GaussianPolicyWithLSTM, self).__init__()
        
        # LSTM-Attention模块用于处理栅格地图
        self.grid_processor = GridMapProcessor(
            map_height=map_height, 
            map_width=map_width,
            lstm_hidden_dim=128,
            output_dim=lstm_output_dim
        )
        
        # 计算总输入维度
        total_state_dim = laser_dim + lstm_output_dim + four_dim
        
        self.fc1 = nn.Linear(total_state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)
        
        self.apply(weights_init_)
        
        # 动作缩放参数（线速度[0,1]，角速度[-1,1]）
        self.action_scale = torch.FloatTensor([0.5, 1.0]).to(device)
        self.action_bias = torch.FloatTensor([0.5, 0.0]).to(device)
        
    def forward(self, laser, grid_map, four_dim, lstm_hidden=None):
        """
        Args:
            laser: 激光雷达数据 (batch_size, laser_dim)
            grid_map: 栅格地图 (batch_size, 1, height, width)
            four_dim: 四维向量 (batch_size, 4)
            lstm_hidden: LSTM隐藏状态
        """
        # 通过LSTM-Attention处理栅格地图
        map_features, attention_weights, lstm_hidden = self.grid_processor(grid_map, lstm_hidden)
        
        # 拼接所有特征
        state = torch.cat([laser, map_features, four_dim], dim=1)
        
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        mean = self.mean(x)
        log_std = self.log_std(x)
        log_std = torch.clamp(log_std, min=-20, max=2)
        
        return mean, log_std, attention_weights, lstm_hidden
        
    def sample(self, laser, grid_map, four_dim, lstm_hidden=None):
        mean, log_std, attention_weights, lstm_hidden = self.forward(
            laser, grid_map, four_dim, lstm_hidden
        )
        std = log_std.exp()
        normal = Normal(mean, std)
        x_t = normal.rsample()  # 重参数化技巧
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)
        
        # 对tanh变换进行修正
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        mean = torch.tanh(mean) * self.action_scale + self.action_bias
        
        return action, log_prob, mean, attention_weights, lstm_hidden

class SACWithLSTM(object):
    """
    集成LSTM-Attention的SAC算法
    创新点：
    1. LSTM + Attention机制处理栅格地图（创新点1）
    2. 自动调整温度参数α
    3. 输入：激光雷达 + LSTM提取的栅格地图特征 + 四维向量(DG, DO, AO, MA)
    4. 输出：连续的线速度和角速度
    """
    def __init__(self, laser_dim, four_dim, action_dim, 
                 hidden_dim=256, lstm_output_dim=64,
                 map_height=84, map_width=84,
                 lr=3e-4, gamma=0.99, tau=0.005, alpha=0.2, 
                 automatic_entropy_tuning=True,
                 alpha_clip_enabled=True, alpha_min=0.05, alpha_max=0.4):
        
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.laser_dim = laser_dim
        self.four_dim = four_dim
        self.action_dim = action_dim
        
        # 性能感知α裁剪参数
        self.alpha_clip_enabled = alpha_clip_enabled
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        
        self.device = device
        
        # 创建Q网络
        self.critic = QNetworkWithLSTM(
            laser_dim, four_dim, action_dim, hidden_dim, 
            lstm_output_dim, map_height, map_width
        ).to(device)
        self.critic_target = QNetworkWithLSTM(
            laser_dim, four_dim, action_dim, hidden_dim, 
            lstm_output_dim, map_height, map_width
        ).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)
        
        # 创建策略网络
        self.policy = GaussianPolicyWithLSTM(
            laser_dim, four_dim, action_dim, hidden_dim, 
            lstm_output_dim, map_height, map_width
        ).to(device)
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        
        # 自动调整温度参数
        self.automatic_entropy_tuning = automatic_entropy_tuning
        if self.automatic_entropy_tuning:
            self.target_entropy = -torch.prod(torch.Tensor([action_dim]).to(self.device)).item()
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)
        
        self.iter_count = 0
        
    def process_state(self, state):
        """处理状态字典，提取各个组件"""
        if isinstance(state, dict):
            laser = state['laser']
            grid_map = state['grid_map']
            four_dim = state['four_dim']
            lstm_hidden = state.get('lstm_hidden', None)
            return laser, grid_map, four_dim, lstm_hidden
        else:
            raise ValueError("State must be a dictionary with 'laser', 'grid_map', and 'four_dim' keys")
    
    def get_action(self, state, evaluate=False):
        """
        根据当前状态选择动作
        evaluate: 如果为True，返回确定性动作（均值）
        """
        laser, grid_map, four_dim, lstm_hidden = self.process_state(state)
        
        # 转换为tensor并添加batch维度
        laser_tensor = torch.FloatTensor(laser).to(self.device).unsqueeze(0)
        grid_map_tensor = torch.FloatTensor(grid_map).to(self.device).unsqueeze(0).div(255.0)
        four_dim_tensor = torch.FloatTensor(four_dim).to(self.device).unsqueeze(0)
        
        with torch.no_grad():
            if evaluate:
                _, _, action, _, new_hidden = self.policy.sample(
                    laser_tensor, grid_map_tensor, four_dim_tensor, lstm_hidden
                )
            else:
                action, _, _, _, new_hidden = self.policy.sample(
                    laser_tensor, grid_map_tensor, four_dim_tensor, lstm_hidden
                )
        
        action = action.detach().cpu().numpy()[0]
        return action, new_hidden
    
    def train(self, replay_buffer, batch_size=256):
        """训练SAC网络"""
        # 从回放缓冲区采样
        batch_states, batch_actions, batch_rewards, batch_dones, batch_next_states = \
            replay_buffer.sample_batch(batch_size)
        
        # 处理状态
        laser_batch = []
        grid_map_batch = []
        four_dim_batch = []
        next_laser_batch = []
        next_grid_map_batch = []
        next_four_dim_batch = []
        
        for i in range(batch_size):
            l, g, f, _ = self.process_state(batch_states[i])
            laser_batch.append(l)
            grid_map_batch.append(g)
            four_dim_batch.append(f)
            
            nl, ng, nf, _ = self.process_state(batch_next_states[i])
            next_laser_batch.append(nl)
            next_grid_map_batch.append(ng)
            next_four_dim_batch.append(nf)
        
        # 使用 np.stack 替代 np.array 以确保维度正确堆叠
        # 注意：这里假设所有 grid_map 都是 (1, H, W) 形状
        try:
            laser = torch.FloatTensor(np.stack(laser_batch)).to(self.device)
            grid_map = torch.FloatTensor(np.stack(grid_map_batch)).to(self.device).div(255.0)
            four_dim = torch.FloatTensor(np.stack(four_dim_batch)).to(self.device)
            action = torch.FloatTensor(np.stack(batch_actions)).to(self.device)
            reward = torch.FloatTensor(np.stack(batch_rewards)).to(self.device)
            next_laser = torch.FloatTensor(np.stack(next_laser_batch)).to(self.device)
            next_grid_map = torch.FloatTensor(np.stack(next_grid_map_batch)).to(self.device).div(255.0)
            next_four_dim = torch.FloatTensor(np.stack(next_four_dim_batch)).to(self.device)
            done = torch.FloatTensor(np.stack(batch_dones)).to(self.device)
        except ValueError as e:
            print(f"Error stacking batch: {e}")
            print(f"Grid map shapes: {[g.shape for g in grid_map_batch[:5]]}...")
            raise ValueError("Replay Buffer 中可能混入了不同形状的数据（例如旧的84x84和新的50x50）。请清空Buffer或删除旧的Buffer文件后重试。")
        
        with torch.no_grad():
            # 计算下一个状态的动作和对数概率
            next_state_action, next_state_log_pi, _, _, _ = self.policy.sample(
                next_laser, next_grid_map, next_four_dim
            )
            # 计算目标Q值
            q1_next_target, q2_next_target, _ = self.critic_target(
                next_laser, next_grid_map, next_four_dim, next_state_action
            )
            min_q_next_target = torch.min(q1_next_target, q2_next_target) - self.alpha * next_state_log_pi
            next_q_value = reward + (1 - done) * self.gamma * min_q_next_target
        
        # 更新Q网络
        q1, q2, _ = self.critic(laser, grid_map, four_dim, action)
        q1_loss = F.mse_loss(q1, next_q_value)
        q2_loss = F.mse_loss(q2, next_q_value)
        q_loss = q1_loss + q2_loss
        
        self.critic_optimizer.zero_grad()
        q_loss.backward()
        self.critic_optimizer.step()
        
        # 更新策略网络
        pi, log_pi, _, _, _ = self.policy.sample(laser, grid_map, four_dim)
        q1_pi, q2_pi, _ = self.critic(laser, grid_map, four_dim, pi)
        min_q_pi = torch.min(q1_pi, q2_pi)
        
        policy_loss = ((self.alpha * log_pi) - min_q_pi).mean()
        
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()
        
        # 更新温度参数α（带性能感知裁剪）
        if self.automatic_entropy_tuning:
            alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
            
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            
            # 应用性能感知裁剪
            if self.alpha_clip_enabled:
                self.alpha = self.log_alpha.exp()
                self.alpha = torch.clamp(
                    self.alpha,
                    min=self.alpha_min,
                    max=self.alpha_max
                )
                self.log_alpha.data = torch.log(self.alpha)
            else:
                self.alpha = self.log_alpha.exp()
            
            alpha_tlogs = self.alpha.clone()
        else:
            alpha_loss = torch.tensor(0.).to(self.device)
            alpha_tlogs = torch.tensor(self.alpha)
        
        # 软更新目标网络
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        self.iter_count += 1
        
        return q_loss.item(), policy_loss.item(), alpha_loss.item(), alpha_tlogs.item()
    
    def set_alpha_bounds(self, alpha_min, alpha_max):
        """
        动态设置α的裁剪边界（性能感知机制）
        
        Args:
            alpha_min: α的最小值
            alpha_max: α的最大值
        """
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        print(f"📊 α边界更新: [{alpha_min:.3f}, {alpha_max:.3f}]")
    
    def save(self, filename, directory):
        torch.save(self.critic.state_dict(), '%s/%s_critic.pth' % (directory, filename))
        torch.save(self.critic_optimizer.state_dict(), '%s/%s_critic_optimizer.pth' % (directory, filename))
        
        torch.save(self.policy.state_dict(), '%s/%s_policy.pth' % (directory, filename))
        torch.save(self.policy_optimizer.state_dict(), '%s/%s_policy_optimizer.pth' % (directory, filename))
        
        if self.automatic_entropy_tuning:
            torch.save(self.log_alpha, '%s/%s_log_alpha.pth' % (directory, filename))
            torch.save(self.alpha_optimizer.state_dict(), '%s/%s_alpha_optimizer.pth' % (directory, filename))
    
    def load(self, filename, directory):
        self.critic.load_state_dict(torch.load('%s/%s_critic.pth' % (directory, filename)))
        self.critic_optimizer.load_state_dict(torch.load('%s/%s_critic_optimizer.pth' % (directory, filename)))
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        self.policy.load_state_dict(torch.load('%s/%s_policy.pth' % (directory, filename)))
        self.policy_optimizer.load_state_dict(torch.load('%s/%s_policy_optimizer.pth' % (directory, filename)))
        
        if self.automatic_entropy_tuning:
            self.log_alpha = torch.load('%s/%s_log_alpha.pth' % (directory, filename))
            self.alpha_optimizer.load_state_dict(torch.load('%s/%s_alpha_optimizer.pth' % (directory, filename)))
            self.alpha = self.log_alpha.exp()
