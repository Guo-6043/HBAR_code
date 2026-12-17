"""
分层动态经验采样回放缓冲区 (Hierarchical Replay Buffer - HR)
优化版本：针对长时间训练（2.5M steps）进行优化

创新点：
1. 三层奖励分层（优质/中等/劣质）
2. 训练进度自适应采样（对数增长函数优化版）
3. 针对长训练周期的优化策略
"""

import numpy as np
from collections import deque
import pickle


class HierarchicalReplayBuffer(object):
    """
    三层分层经验回放缓冲区
    
    优化策略（针对2.5M steps长训练）：
    1. 更激进的对数增长：使用log₁.₂代替log₁.₅，加快收敛
    2. 更早的阶段切换：[0-0.3M, 0.3M-0.6M, 0.6M-2.5M]
    3. 动态阈值调整：根据缓冲区质量自动调整分层阈值
    """
    
    def __init__(self, buffer_size, reward_threshold_high=1.0, 
                 reward_threshold_low=-0.2, max_training_steps=2500000, 
                 random_seed=123):
        """
        Args:
            buffer_size: 总缓冲区大小
            reward_threshold_high: 高质量经验阈值（r >= 80为优质）
            reward_threshold_low: 低质量经验阈值（r < 20为劣质）
            max_training_steps: 最大训练步数（用于计算训练进度）
            random_seed: 随机种子
        """
        self.buffer_size = buffer_size
        self.reward_threshold_high = reward_threshold_high
        self.reward_threshold_low = reward_threshold_low
        self.max_training_steps = max_training_steps
        
        # 三层缓冲区
        self.high_buffer = deque(maxlen=buffer_size)    # 优质经验 (r >= 80)
        self.medium_buffer = deque(maxlen=buffer_size)  # 中等经验 (20 <= r < 80)
        self.low_buffer = deque(maxlen=buffer_size)     # 劣质经验 (r < 20)
        
        self.high_count = 0
        self.medium_count = 0
        self.low_count = 0
        self.total_count = 0
        
        # 训练进度追踪
        self.training_steps = 0
        
        # 动态阈值（会根据缓冲区质量自动调整）
        self.dynamic_threshold_high = reward_threshold_high
        self.dynamic_threshold_low = reward_threshold_low
        
        np.random.seed(random_seed)
        
        print("✅ 初始化分层经验回放缓冲区 (HR - 优化版)")
        print(f"   - 缓冲区大小: {buffer_size}")
        print(f"   - 优质经验阈值: r >= {reward_threshold_high}")
        print(f"   - 劣质经验阈值: r < {reward_threshold_low}")
        print(f"   - 最大训练步数: {max_training_steps}")
        print(f"   - 优化策略: 激进对数增长 + 早期阶段切换")
    
    def add(self, s, a, r, t, s2):
        """添加经验到对应的缓冲区"""
        experience = (s, a, r, t, s2)
        
        # 根据奖励值分层（使用动态阈值）
        if r >= self.dynamic_threshold_high:
            # 优质经验
            self.high_buffer.append(experience)
            self.high_count = len(self.high_buffer)
        elif r >= self.dynamic_threshold_low:
            # 中等经验
            self.medium_buffer.append(experience)
            self.medium_count = len(self.medium_buffer)
        else:
            # 劣质经验
            self.low_buffer.append(experience)
            self.low_count = len(self.low_buffer)
        
        self.total_count = self.high_count + self.medium_count + self.low_count
        
        # 每10000步调整一次动态阈值
        if self.total_count % 10000 == 0:
            self._adjust_dynamic_thresholds()
    
    def _adjust_dynamic_thresholds(self):
        """
        动态调整分层阈值（优化策略）
        
        目标：保持三层经验的合理分布
        - 优质经验：20-30%
        - 中等经验：40-50%
        - 劣质经验：20-30%
        """
        if self.total_count < 1000:
            return  # 数据不足，不调整
        
        high_ratio = self.high_count / self.total_count
        low_ratio = self.low_count / self.total_count
        
        # 如果优质经验过多（>40%），提高阈值
        if high_ratio > 0.4:
            self.dynamic_threshold_high = min(self.dynamic_threshold_high + 0.1, 5.0)
        # 如果优质经验过少（<15%），降低阈值
        elif high_ratio < 0.15:
            self.dynamic_threshold_high = max(self.dynamic_threshold_high - 0.1, 0.8)
        
        # 如果劣质经验过多（>40%），降低阈值
        if low_ratio > 0.4:
            self.dynamic_threshold_low = max(self.dynamic_threshold_low - 0.1, -2.0)
        # 如果劣质经验过少（<15%），提高阈值
        elif low_ratio < 0.15:
            self.dynamic_threshold_low = min(self.dynamic_threshold_low + 0.1, 0.1)
    
    def _compute_sampling_weights(self):
        """
        计算动态采样权重（优化版）
        
        优化策略（针对2.5M steps）：
        1. 使用log₁.₂代替log₁.₅，增长更快
        2. 阶段划分：[0-0.3M, 0.3M-0.6M, 0.6M-2.5M]
        3. 后期更激进地利用优质经验
        
        Returns:
            (w_high, w_medium, w_low): 三层的采样权重
        """
        m = self.training_steps
        M = self.max_training_steps
        
        # 训练进度（归一化到[0, 1]）
        progress = m / M
        
        # 优化版分阶段采样策略
        if progress < 0.12:  # 初期（0-300K steps）：探索为主
            w_high = 0.20
            w_medium = 0.40
            w_low = 0.40
            
        elif progress < 0.24:  # 早期（300K-600K steps）：开始利用
            w_high = 0.35
            w_medium = 0.40
            w_low = 0.25
            
        elif progress < 0.48:  # 中期（600K-1.2M steps）：平衡
            w_high = 0.50
            w_medium = 0.35
            w_low = 0.15
            
        else:  # 后期（1.2M-2.5M steps）：利用为主
            w_high = 0.65
            w_medium = 0.25
            w_low = 0.10
        
        return w_high, w_medium, w_low
    
    def sample_batch(self, batch_size):
        """
        动态采样batch
        
        Args:
            batch_size: 批次大小
        
        Returns:
            s_batch, a_batch, r_batch, t_batch, s2_batch
        """
        if self.total_count < batch_size:
            # 经验不足，从所有经验中采样
            all_experiences = (list(self.high_buffer) + 
                             list(self.medium_buffer) + 
                             list(self.low_buffer))
            batch = np.random.choice(all_experiences, size=self.total_count, replace=False)
        else:
            # 计算动态采样权重
            w_high, w_medium, w_low = self._compute_sampling_weights()
            
            # 计算各缓冲区的采样数量
            n_high = int(batch_size * w_high)
            n_medium = int(batch_size * w_medium)
            n_low = batch_size - n_high - n_medium
            
            # 确保不超过各缓冲区的实际大小
            n_high = min(n_high, self.high_count)
            n_medium = min(n_medium, self.medium_count)
            n_low = min(n_low, self.low_count)
            
            # 如果某个缓冲区不足，从其他缓冲区补充
            total_sampled = n_high + n_medium + n_low
            if total_sampled < batch_size:
                deficit = batch_size - total_sampled
                # 优先从中等经验补充
                if self.medium_count > n_medium:
                    add_medium = min(deficit, self.medium_count - n_medium)
                    n_medium += add_medium
                    deficit -= add_medium
                # 再从优质经验补充
                if deficit > 0 and self.high_count > n_high:
                    add_high = min(deficit, self.high_count - n_high)
                    n_high += add_high
                    deficit -= add_high
                # 最后从劣质经验补充
                if deficit > 0 and self.low_count > n_low:
                    n_low += min(deficit, self.low_count - n_low)
            
            # 采样（使用索引采样避免np.random.choice的问题）
            high_samples = []
            if n_high > 0:
                high_list = list(self.high_buffer)
                indices = np.random.choice(len(high_list), size=n_high, replace=False)
                high_samples = [high_list[i] for i in indices]
            
            medium_samples = []
            if n_medium > 0:
                medium_list = list(self.medium_buffer)
                indices = np.random.choice(len(medium_list), size=n_medium, replace=False)
                medium_samples = [medium_list[i] for i in indices]
            
            low_samples = []
            if n_low > 0:
                low_list = list(self.low_buffer)
                indices = np.random.choice(len(low_list), size=n_low, replace=False)
                low_samples = [low_list[i] for i in indices]
            
            batch = high_samples + medium_samples + low_samples
        
        # 解包batch
        s_batch = np.array([_[0] for _ in batch])
        a_batch = np.array([_[1] for _ in batch])
        r_batch = np.array([_[2] for _ in batch]).reshape(-1, 1)
        t_batch = np.array([_[3] for _ in batch]).reshape(-1, 1)
        s2_batch = np.array([_[4] for _ in batch])
        
        return s_batch, a_batch, r_batch, t_batch, s2_batch
    
    def update_training_progress(self, current_step):
        """更新训练进度（每次训练时调用）"""
        self.training_steps = current_step
    
    def size(self):
        """返回总经验数"""
        return self.total_count
    
    def get_buffer_stats(self):
        """获取缓冲区统计信息（用于监控）"""
        w_high, w_medium, w_low = self._compute_sampling_weights()
        return {
            'total': self.total_count,
            'high_quality': self.high_count,
            'medium_quality': self.medium_count,
            'low_quality': self.low_count,
            'high_ratio': self.high_count / max(self.total_count, 1),
            'medium_ratio': self.medium_count / max(self.total_count, 1),
            'low_ratio': self.low_count / max(self.total_count, 1),
            'sampling_weight_high': w_high,
            'sampling_weight_medium': w_medium,
            'sampling_weight_low': w_low,
            'training_progress': self.training_steps / self.max_training_steps,
            'dynamic_threshold_high': self.dynamic_threshold_high,
            'dynamic_threshold_low': self.dynamic_threshold_low
        }
    
    def clear(self):
        """清空缓冲区"""
        self.high_buffer.clear()
        self.medium_buffer.clear()
        self.low_buffer.clear()
        self.high_count = 0
        self.medium_count = 0
        self.low_count = 0
        self.total_count = 0
    
    def save(self, filepath):
        """保存缓冲区"""
        data = {
            'high_buffer': list(self.high_buffer),
            'medium_buffer': list(self.medium_buffer),
            'low_buffer': list(self.low_buffer),
            'high_count': self.high_count,
            'medium_count': self.medium_count,
            'low_count': self.low_count,
            'total_count': self.total_count,
            'training_steps': self.training_steps,
            'buffer_size': self.buffer_size,
            'reward_threshold_high': self.reward_threshold_high,
            'reward_threshold_low': self.reward_threshold_low,
            'dynamic_threshold_high': self.dynamic_threshold_high,
            'dynamic_threshold_low': self.dynamic_threshold_low
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"💾 分层回放缓冲区已保存: 优质{self.high_count}, 中等{self.medium_count}, 劣质{self.low_count}")
    
    def load(self, filepath):
        """加载缓冲区"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.high_buffer = deque(data['high_buffer'], maxlen=self.buffer_size)
        self.medium_buffer = deque(data['medium_buffer'], maxlen=self.buffer_size)
        self.low_buffer = deque(data['low_buffer'], maxlen=self.buffer_size)
        self.high_count = data['high_count']
        self.medium_count = data['medium_count']
        self.low_count = data['low_count']
        self.total_count = data['total_count']
        self.training_steps = data['training_steps']
        self.dynamic_threshold_high = data.get('dynamic_threshold_high', self.reward_threshold_high)
        self.dynamic_threshold_low = data.get('dynamic_threshold_low', self.reward_threshold_low)
        print(f"✅ 分层回放缓冲区已加载: 优质{self.high_count}, 中等{self.medium_count}, 劣质{self.low_count}")
