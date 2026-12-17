"""
Data structure for implementing experience replay
Author: Patrick Emami
"""
import random
from collections import deque
import pickle

import numpy as np


class ReplayBuffer(object):
    def __init__(self, buffer_size, random_seed=123):
        """
        The right side of the deque contains the most recent experiences
        """
        self.buffer_size = buffer_size
        self.count = 0
        self.buffer = deque()
        random.seed(random_seed)

    def add(self, s, a, r, t, s2):
        experience = (s, a, r, t, s2)
        if self.count < self.buffer_size:
            self.buffer.append(experience)
            self.count += 1
        else:
            self.buffer.popleft()
            self.buffer.append(experience)

    def size(self):
        return self.count

    def sample_batch(self, batch_size):
        batch = []

        if self.count < batch_size:
            batch = random.sample(self.buffer, self.count)
        else:
            batch = random.sample(self.buffer, batch_size)

        s_batch = np.array([_[0] for _ in batch])
        a_batch = np.array([_[1] for _ in batch])
        r_batch = np.array([_[2] for _ in batch]).reshape(-1, 1)
        t_batch = np.array([_[3] for _ in batch]).reshape(-1, 1)
        s2_batch = np.array([_[4] for _ in batch])

        return s_batch, a_batch, r_batch, t_batch, s2_batch

    def clear(self):
        self.buffer.clear()
        self.count = 0
    
    def save(self, filepath):
        """
        保存回放缓冲区到文件
        Args:
            filepath: 保存路径（.pkl文件）
        """
        data = {
            'buffer': list(self.buffer),  # deque转list
            'count': self.count,
            'buffer_size': self.buffer_size
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"💾 回放缓冲区已保存: {self.count} 条经验")
    
    def load(self, filepath):
        """
        从文件加载回放缓冲区
        Args:
            filepath: 加载路径（.pkl文件）
        """
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.buffer = deque(data['buffer'], maxlen=self.buffer_size)
        self.count = data['count']
        print(f"✅ 回放缓冲区已加载: {self.count} 条经验")
