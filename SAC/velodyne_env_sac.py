import math
import os
import random
import subprocess
import time
from os import path

import numpy as np
import rospy
import sensor_msgs.point_cloud2 as pc2
from gazebo_msgs.msg import ModelState
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from quaternion import quaternion as Quaternion
from std_srvs.srv import Empty
from visualization_msgs.msg import Marker
from visualization_msgs.msg import MarkerArray
from quaternion import from_euler_angles
from quaternion import as_euler_angles
from lstm_attention import create_grid_map


GOAL_REACHED_DIST = 0.5       # 定义了机器人到达目标点的判定距离阈值
COLLISION_DIST = 0.35         # 定义了碰撞检测的距离阈值
TIME_DELTA = 0.1              # 定义了仿真环境中每个动作执行的时间间隔
GOAL_SAMPLING_CLEARANCE = 0.45
GOAL_SAMPLING_ATTEMPTS = 200
TD3_GOAL_BOUNDS = (-4.85, 4.85, -4.85, 4.85)


TD3_SHARED_RECT_OBSTACLES = [
    {"type": "rect", "cx": -2.152, "cy": 1.857, "length": 2.5, "width": 0.15, "yaw": 0.0},
    {"type": "rect", "cx": -2.155, "cy": 1.764, "length": 2.75, "width": 0.15, "yaw": -1.5708},
    {"type": "rect", "cx": 2.724, "cy": 3.029, "length": 1.2678, "width": 0.15, "yaw": 0.0},
    {"type": "rect", "cx": 3.2915, "cy": 2.6215, "length": 0.965005, "width": 0.15, "yaw": -1.54994},
    {"type": "rect", "cx": 2.75, "cy": 2.214, "length": 1.25, "width": 0.15, "yaw": 3.14159},
    {"type": "rect", "cx": 2.1825, "cy": 2.6215, "length": 0.965005, "width": 0.15, "yaw": 1.61372},
    {"type": "rect", "cx": -2.89576, "cy": -2.49088, "length": 1.97704, "width": 0.15, "yaw": 1.09459},
    {"type": "rect", "cx": -1.97077, "cy": -2.49088, "length": 2.06356, "width": 0.15, "yaw": -1.01325},
    {"type": "rect", "cx": -2.38953, "cy": -3.28527, "length": 2.0, "width": 0.15, "yaw": 3.14159},
    {"type": "rect", "cx": 2.38813, "cy": -2.48047, "length": 1.75, "width": 0.15, "yaw": 0.0},
    {"type": "rect", "cx": 3.20562, "cy": -1.28798, "length": 2.5, "width": 0.15, "yaw": 1.5708},
    {"type": "rect", "cx": 4.78412, "cy": -3.73836, "length": 1.5, "width": 0.8, "yaw": 0.0},
    {"type": "rect", "cx": -4.34248, "cy": -0.532954, "length": 0.9, "width": 0.4, "yaw": 0.0},
    {"type": "rect", "cx": -4.48077, "cy": 1.50863, "length": 1.0, "width": 1.0, "yaw": 0.0},
]

TD3_SHARED_BOX_OBSTACLES = [
    {"type": "rect", "cx": 3.96847, "cy": 0.977565, "length": 0.5, "width": 0.4, "yaw": 0.0},
    {"type": "rect", "cx": 0.006438, "cy": -3.96264, "length": 0.5, "width": 0.4, "yaw": 0.0},
    {"type": "rect", "cx": -4.88373, "cy": 2.96722, "length": 0.5, "width": 0.4, "yaw": 0.0},
]

TD3_STATIC_ONLY_OBSTACLES = [
    {"type": "rect", "cx": -0.0158, "cy": 3.98725, "length": 0.5, "width": 0.4, "yaw": 0.0},
]

TD3_SHARED_CIRCLE_OBSTACLES = [
    {"type": "circle", "cx": -4.57173, "cy": 4.55086, "radius": 0.18},
]

TD3_DYNAMIC_SWEEP_OBSTACLES = [
    {"type": "capsule", "x1": -1.5, "y1": -0.6, "x2": 1.5, "y2": -0.6, "radius": 0.15},
    {"type": "capsule", "x1": 1.0, "y1": 1.0, "x2": 1.0, "y2": 2.5, "radius": 0.15},
]


# ============================================================================
# 混合自适应奖励框架 (Hybrid Adaptive Reward Framework - HARF)
# ============================================================================

class EnvironmentComplexityEstimator:
    """
    环境复杂度在线估计器
    
    创新点：
    1. 实时估计环境复杂度（障碍物密度 + 动态性 + 通道宽度）
    2. 动态障碍物变化率检测
    3. 低计算开销（O(n)，n为激光点数）
    """
    
    def __init__(self):
        """初始化估计器"""
        self.last_laser = None
        self.complexity_ema = None  # 指数移动平均
        self.ema_alpha = 0.3        # EMA平滑系数
        
    def compute_obstacle_density(self, laser_data):
        """
        计算障碍物密度
        Args:
            laser_data: 激光雷达数据数组
        Returns:
            density: 0-1范围的密度值
        """
        laser_array = np.array(laser_data)
        # 统计1.5m内的障碍物比例
        close_count = np.sum(laser_array < 1.5)
        density = close_count / len(laser_array)
        return density
    
    def compute_dynamic_risk(self, laser_data):
        """
        检测动态障碍物风险
        通过激光数据变化率判断动态障碍物
        
        Args:
            laser_data: 当前激光雷达数据
        Returns:
            dynamic_risk: 0-1范围的动态风险值
        """
        if self.last_laser is None:
            self.last_laser = np.array(laser_data)
            return 0.0
        
        # 计算激光变化率
        current_laser = np.array(laser_data)
        laser_change = np.abs(current_laser - self.last_laser)
        
        # 检测显著变化（动态障碍物接近或远离）
        significant_change = np.sum(laser_change > 0.05)  # 0.05m阈值
        dynamic_risk = significant_change / len(laser_data)
        
        # 更新历史数据
        self.last_laser = current_laser.copy()
        
        # 归一化到[0, 1]
        dynamic_risk = min(1.0, dynamic_risk * 5.0)
        
        return dynamic_risk
    
    def compute_passage_width(self, laser_data):
        """
        计算通道宽度指标
        Args:
            laser_data: 激光雷达数据
        Returns:
            passage_score: 0-1，0表示宽敞，1表示狭窄
        """
        laser_array = np.array(laser_data)
        min_laser = np.min(laser_array)
        
        # 计算前方开阔度（中心±30度）
        center_idx = len(laser_data) // 2
        front_width = 20  # ±20个激光点
        front_lasers = laser_array[max(0, center_idx-front_width):
                                   min(len(laser_data), center_idx+front_width)]
        front_mean = np.mean(front_lasers)
        
        # 狭窄度评分
        if min_laser < 0.5:
            passage_score = 1.0  # 非常狭窄
        elif front_mean < 1.0:
            passage_score = 0.7  # 较狭窄
        elif front_mean < 2.0:
            passage_score = 0.4  # 适中
        else:
            passage_score = 0.1  # 开阔
        
        return passage_score
    
    def estimate_complexity(self, laser_data):
        """
        综合估计环境复杂度
        
        Args:
            laser_data: 激光雷达数据
        Returns:
            complexity: 0-1范围的复杂度值
        """
        # 1. 障碍物密度 (权重: 0.35)
        density = self.compute_obstacle_density(laser_data)
        
        # 2. 动态风险 (权重: 0.30)
        dynamic_risk = self.compute_dynamic_risk(laser_data)
        
        # 3. 通道狭窄度 (权重: 0.35)
        passage_score = self.compute_passage_width(laser_data)
        
        # 加权组合
        complexity = (0.35 * density + 
                     0.30 * dynamic_risk + 
                     0.35 * passage_score)
        
        # EMA平滑（避免剧烈波动）
        if self.complexity_ema is None:
            self.complexity_ema = complexity
        else:
            self.complexity_ema = (self.ema_alpha * complexity + 
                                  (1 - self.ema_alpha) * self.complexity_ema)
        
        return self.complexity_ema
    
    def reset(self):
        """重置估计器状态（每个episode开始时调用）"""
        self.last_laser = None
        self.complexity_ema = None


def point_in_rotated_rect(x, y, cx, cy, length, width, yaw, inflation=0.0):
    """判断点是否落在带膨胀边界的旋转矩形内。"""
    dx = x - cx
    dy = y - cy
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)

    local_x = dx * cos_yaw + dy * sin_yaw
    local_y = -dx * sin_yaw + dy * cos_yaw

    half_length = length / 2.0 + inflation
    half_width = width / 2.0 + inflation
    return abs(local_x) <= half_length and abs(local_y) <= half_width


def point_in_circle(x, y, cx, cy, radius, inflation=0.0):
    inflated_radius = radius + inflation
    return (x - cx) ** 2 + (y - cy) ** 2 <= inflated_radius ** 2


def point_in_capsule(x, y, x1, y1, x2, y2, radius, inflation=0.0):
    inflated_radius = radius + inflation
    segment_dx = x2 - x1
    segment_dy = y2 - y1
    segment_len_sq = segment_dx ** 2 + segment_dy ** 2

    if segment_len_sq == 0:
        return point_in_circle(x, y, x1, y1, radius, inflation)

    projection = ((x - x1) * segment_dx + (y - y1) * segment_dy) / segment_len_sq
    projection = max(0.0, min(1.0, projection))
    closest_x = x1 + projection * segment_dx
    closest_y = y1 + projection * segment_dy

    return (x - closest_x) ** 2 + (y - closest_y) ** 2 <= inflated_radius ** 2


def build_td3_goal_obstacles(include_top_box=True, include_dynamic_sweeps=False):
    obstacles = []
    obstacles.extend(TD3_SHARED_RECT_OBSTACLES)
    obstacles.extend(TD3_SHARED_BOX_OBSTACLES)
    obstacles.extend(TD3_SHARED_CIRCLE_OBSTACLES)

    if include_top_box:
        obstacles.extend(TD3_STATIC_ONLY_OBSTACLES)

    if include_dynamic_sweeps:
        obstacles.extend(TD3_DYNAMIC_SWEEP_OBSTACLES)

    return obstacles


def is_valid_td3_goal_position(x, y, obstacles, bounds=TD3_GOAL_BOUNDS, clearance=GOAL_SAMPLING_CLEARANCE):
    xmin, xmax, ymin, ymax = bounds
    if x < xmin or x > xmax or y < ymin or y > ymax:
        return False

    for obstacle in obstacles:
        if obstacle["type"] == "rect":
            if point_in_rotated_rect(
                x, y,
                obstacle["cx"], obstacle["cy"],
                obstacle["length"], obstacle["width"],
                obstacle["yaw"],
                inflation=clearance,
            ):
                return False
        elif obstacle["type"] == "circle":
            if point_in_circle(
                x, y,
                obstacle["cx"], obstacle["cy"],
                obstacle["radius"],
                inflation=clearance,
            ):
                return False
        elif obstacle["type"] == "capsule":
            if point_in_capsule(
                x, y,
                obstacle["x1"], obstacle["y1"],
                obstacle["x2"], obstacle["y2"],
                obstacle["radius"],
                inflation=clearance,
            ):
                return False

    return True


def check_pos(x, y):
    """
    兼容旧接口，默认按 TD3 静态环境判定。
    新训练脚本会在 GazeboEnv 内按 world 类型使用更精确的版本。
    """
    return is_valid_td3_goal_position(x, y, build_td3_goal_obstacles(include_top_box=True, include_dynamic_sweeps=False))


class GazeboEnv:
    """
    改进的Gazebo环境，支持SAC算法训练
    新增特性：
    1. 固定起点模式（左下方）
    2. 固定终点/随机终点模式
    3. 栅格地图生成
    4. 四维向量(DG, DO, AO, MA)
    5. 分阶段奖励函数
    """

    def __init__(self, launchfile, environment_dim, training_radius=2.0, 
                 mode='random', use_curriculum=False, use_lstm_memory=False):
        """
        Args:
            launchfile: ROS launch文件名
            environment_dim: 激光雷达数据维度
            training_radius: 训练半径（用于课程学习）
            mode: 训练模式 'fixed' (固定终点) 或 'random' (随机终点)
            use_curriculum: 是否使用课程学习（仅在random模式下生效）
            use_lstm_memory: 是否启用LSTM跨时间步记忆功能
        """
        self.environment_dim = environment_dim
        self.training_radius = training_radius
        self.mode = mode
        self.use_curriculum = use_curriculum and (mode == 'random')
        self.use_lstm_memory = use_lstm_memory
        self.launchfile = launchfile
        self.goal_sampling_profile = self._build_goal_sampling_profile(launchfile)
        
        # 固定起点
        self.fixed_start_x = -4.0
        self.fixed_start_y = -4.0
        
        # 固定终点
        self.fixed_goal_x = 4.0
        self.fixed_goal_y = 4.0
        
        self.odom_x = 0
        self.odom_y = 0

        self.goal_x = 1
        self.goal_y = 0.0

        self.upper = 5.0
        self.lower = -5.0
        self.velodyne_data = np.ones(self.environment_dim) * 10
        self.last_odom = None
        self.last_distance = None
        self.initial_distance = None  # 记录初始距离用于分阶段奖励
        
        # 初始化环境复杂度估计器（HARF框架）
        self.complexity_estimator = EnvironmentComplexityEstimator()
        
        # ✨ 新增：LSTM隐藏状态（用于跨时间步记忆）
        self.lstm_hidden = None

        self.set_self_state = ModelState()
        self.set_self_state.model_name = "p3dx"
        self.set_self_state.pose.position.x = 0.0
        self.set_self_state.pose.position.y = 0.0
        self.set_self_state.pose.position.z = 0.0
        self.set_self_state.pose.orientation.x = 0.0
        self.set_self_state.pose.orientation.y = 0.0
        self.set_self_state.pose.orientation.z = 0.0
        self.set_self_state.pose.orientation.w = 1.0

        self.gaps = [[-np.pi / 2 - 0.03, -np.pi / 2 + np.pi / self.environment_dim]]
        for m in range(self.environment_dim - 1):
            self.gaps.append(
                [self.gaps[m][1], self.gaps[m][1] + np.pi / self.environment_dim]
            )
        self.gaps[-1][-1] += 0.03

        print("Roscore launched!")

        # Launch the simulation with the given launchfile name
        rospy.init_node("gym", anonymous=True)

        # Set up the ROS publishers and subscribers
        self.vel_pub = rospy.Publisher("/p3dx/cmd_vel", Twist, queue_size=1)
        self.set_state = rospy.Publisher(
            "gazebo/set_model_state", ModelState, queue_size=10
        )
        self.unpause = rospy.ServiceProxy("/gazebo/unpause_physics", Empty)
        self.pause = rospy.ServiceProxy("/gazebo/pause_physics", Empty)
        self.reset_proxy = rospy.ServiceProxy("/gazebo/reset_world", Empty)
        self.publisher = rospy.Publisher("goal_point", MarkerArray, queue_size=3)
        self.publisher2 = rospy.Publisher("linear_velocity", MarkerArray, queue_size=1)
        self.publisher3 = rospy.Publisher("angular_velocity", MarkerArray, queue_size=1)
        self.velodyne = rospy.Subscriber(
            "/velodyne_points", PointCloud2, self.velodyne_callback, queue_size=1
        )
        self.odom = rospy.Subscriber(
            "/p3dx/odom", Odometry, self.odom_callback, queue_size=1
        )

    def _build_goal_sampling_profile(self, launchfile):
        """根据 launch 文件选择对应 world 的目标采样几何。"""
        if launchfile == "SAC_Dynamic.launch":
            return {
                "name": "td3_dynamic",
                "bounds": TD3_GOAL_BOUNDS,
                "obstacles": build_td3_goal_obstacles(
                    include_top_box=False,
                    include_dynamic_sweeps=True,
                ),
            }

        return {
            "name": "td3_static",
            "bounds": TD3_GOAL_BOUNDS,
            "obstacles": build_td3_goal_obstacles(
                include_top_box=True,
                include_dynamic_sweeps=False,
            ),
        }

    def is_goal_position_valid(self, x, y):
        return is_valid_td3_goal_position(
            x,
            y,
            self.goal_sampling_profile["obstacles"],
            bounds=self.goal_sampling_profile["bounds"],
        )

    def sample_goal_global(self):
        xmin, xmax, ymin, ymax = self.goal_sampling_profile["bounds"]

        for _ in range(GOAL_SAMPLING_ATTEMPTS):
            candidate_x = random.uniform(xmin, xmax)
            candidate_y = random.uniform(ymin, ymax)
            if self.is_goal_position_valid(candidate_x, candidate_y):
                return candidate_x, candidate_y

        raise RuntimeError(
            f"无法在 {self.goal_sampling_profile['name']} 环境中采样到合法目标点"
        )

    def sample_goal_in_radius(self, radius):
        for _ in range(GOAL_SAMPLING_ATTEMPTS):
            angle = random.uniform(0.0, 2.0 * np.pi)
            sample_radius = math.sqrt(random.random()) * radius
            candidate_x = self.fixed_start_x + sample_radius * math.cos(angle)
            candidate_y = self.fixed_start_y + sample_radius * math.sin(angle)

            if self.is_goal_position_valid(candidate_x, candidate_y):
                return candidate_x, candidate_y

        print(
            f"⚠️  半径 {radius:.2f}m 内未采样到合法目标点，回退到全局随机采样"
        )
        return self.sample_goal_global()

    def velodyne_callback(self, v):
        data = list(pc2.read_points(v, skip_nans=False, field_names=("x", "y", "z")))
        self.velodyne_data = np.ones(self.environment_dim) * 10
        for i in range(len(data)):
            if data[i][2] > -0.2:
                dot = data[i][0] * 1 + data[i][1] * 0
                mag1 = math.sqrt(math.pow(data[i][0], 2) + math.pow(data[i][1], 2))
                mag2 = math.sqrt(math.pow(1, 2) + math.pow(0, 2))
                beta = math.acos(dot / (mag1 * mag2)) * np.sign(data[i][1])
                dist = math.sqrt(data[i][0] ** 2 + data[i][1] ** 2 + data[i][2] ** 2)

                for j in range(len(self.gaps)):
                    if self.gaps[j][0] <= beta < self.gaps[j][1]:
                        self.velodyne_data[j] = min(self.velodyne_data[j], dist)
                        break

    def odom_callback(self, od_data):
        self.last_odom = od_data

    def get_four_dim_vector(self, distance, theta, min_laser):
        """
        计算四维向量：DG, DO, AO, MA
        DG: 到目标点的距离
        DO: 到最近障碍物的距离
        AO: 到最近障碍物的角度
        MA: 机器人转向目标点所需角度
        """
        DG = distance  # 到目标点的距离
        DO = min_laser  # 到最近障碍物的距离
        
        # 计算到最近障碍物的角度
        min_idx = np.argmin(self.velodyne_data)
        AO = -np.pi / 2 + min_idx * (np.pi / self.environment_dim)  # 最近障碍物的角度
        
        MA = theta  # 机器人转向目标点所需角度
        
        return np.array([DG, DO, AO, MA])

    def step(self, action):
        target = False

        # Publish the robot action
        vel_cmd = Twist()
        vel_cmd.linear.x = action[0]
        vel_cmd.angular.z = action[1]
        self.vel_pub.publish(vel_cmd)
        self.publish_markers(action)

        rospy.wait_for_service("/gazebo/unpause_physics")
        try:
            self.unpause()
        except (rospy.ServiceException) as e:
            print("/gazebo/unpause_physics service call failed")

        time.sleep(TIME_DELTA)

        rospy.wait_for_service("/gazebo/pause_physics")
        try:
            self.pause()
        except (rospy.ServiceException) as e:
            print("/gazebo/pause_physics service call failed")

        # read velodyne laser state
        done, collision, min_laser = self.observe_collision(self.velodyne_data)
        v_state = []
        v_state[:] = self.velodyne_data[:]
        laser_state = [v_state]

        # Calculate robot heading from odometry data
        self.odom_x = self.last_odom.pose.pose.position.x
        self.odom_y = self.last_odom.pose.pose.position.y
        quaternion = Quaternion(
            self.last_odom.pose.pose.orientation.w,
            self.last_odom.pose.pose.orientation.x,
            self.last_odom.pose.pose.orientation.y,
            self.last_odom.pose.pose.orientation.z,
        )
        euler = as_euler_angles(quaternion)
        angle = round(euler[2], 4)

        # Calculate distance to the goal from the robot
        prev_distance = self.last_distance if self.last_distance is not None else 0.0
        distance = np.linalg.norm([
            self.odom_x - self.goal_x, self.odom_y - self.goal_y
        ])

        # Calculate change in distance to the goal
        distance_change = 0.0
        if self.last_distance is not None:
            distance_change = self.last_distance - distance
            # 修复：限制单步最大距离变化，防止里程计跳变导致奖励爆炸
            if distance_change > 0.2:
                distance_change = 0.0
            elif distance_change < -0.2:
                distance_change = 0.0

        # Calculate the relative angle between the robots heading and heading toward the goal
        skew_x = self.goal_x - self.odom_x
        skew_y = self.goal_y - self.odom_y
        dot = skew_x * 1 + skew_y * 0
        mag1 = math.sqrt(math.pow(skew_x, 2) + math.pow(skew_y, 2))
        mag2 = math.sqrt(math.pow(1, 2) + math.pow(0, 2))
        beta = math.acos(dot / (mag1 * mag2))
        if skew_y < 0:
            if skew_x < 0:
                beta = -beta
            else:
                beta = 0 - beta
        theta = beta - angle
        if theta > np.pi:
            theta = np.pi - theta
            theta = -np.pi - theta
        if theta < -np.pi:
            theta = -np.pi - theta
            theta = np.pi - theta

        # Detect if the goal has been reached
        if distance < GOAL_REACHED_DIST:
            target = True
            done = True

        # 获取四维向量
        four_dim_vector = self.get_four_dim_vector(distance, theta, min_laser)
        
        # 生成栅格地图
        grid_map = create_grid_map(
            self.velodyne_data, 
            [self.odom_x, self.odom_y, angle],
            [self.goal_x, self.goal_y],
            map_size=50,
            resolution=0.2
        )

        # 状态组成：激光雷达 + 四维向量 + 栅格地图
        state = {
            'laser': np.array(laser_state).flatten(),
            'four_dim': four_dim_vector,
            'grid_map': grid_map,
            'action': np.array([action[0], action[1]]),
            'lstm_hidden': self.lstm_hidden if self.use_lstm_memory else None
        }
        
        # 使用简化奖励函数（消融实验）
        #reward = self.get_reward_simple_new(
        #    target, collision, distance_change
        #)
        
        # 如需使用HARF奖励函数，取消下面注释并注释上面的简化版本
        
        reward = self.get_reward_HARF_unified(
            target, collision, action, min_laser, distance_change, 
            distance, self.initial_distance, theta, v_state
        )
        
        # 更新last_distance供下一步使用
        self.last_distance = distance
        
        return state, reward, done, target, collision

    def reset(self):
        """重置环境，使用固定起点"""
        rospy.wait_for_service("/gazebo/reset_world")
        try:
            self.reset_proxy()
        except rospy.ServiceException as e:
            print("/gazebo/reset_simulation service call failed")

        # 固定起点在左下方
        angle = np.random.uniform(-np.pi, np.pi)
        quaternion = from_euler_angles(0.0, 0.0, angle)
        object_state = self.set_self_state

        # 设置固定起点
        object_state.pose.position.x = self.fixed_start_x
        object_state.pose.position.y = self.fixed_start_y
        object_state.pose.orientation.x = quaternion.x
        object_state.pose.orientation.y = quaternion.y
        object_state.pose.orientation.z = quaternion.z
        object_state.pose.orientation.w = quaternion.w
        self.set_state.publish(object_state)

        self.odom_x = object_state.pose.position.x
        self.odom_y = object_state.pose.position.y

        # 根据模式设置目标
        self.change_goal()
        
        # randomly scatter boxes in the environment
        self.random_box()
        self.publish_markers([0.0, 0.0])

        rospy.wait_for_service("/gazebo/unpause_physics")
        try:
            self.unpause()
        except (rospy.ServiceException) as e:
            print("/gazebo/unpause_physics service call failed")

        time.sleep(TIME_DELTA)

        rospy.wait_for_service("/gazebo/pause_physics")
        try:
            self.pause()
        except (rospy.ServiceException) as e:
            print("/gazebo/pause_physics service call failed")
            
        v_state = []
        v_state[:] = self.velodyne_data[:]
        laser_state = [v_state]

        distance = np.linalg.norm(
            [self.odom_x - self.goal_x, self.odom_y - self.goal_y]
        )
        
        # 记录初始距离用于分阶段奖励
        self.initial_distance = distance
        self.last_distance = distance
        
        # 重置环境复杂度估计器（HARF框架）
        self.complexity_estimator.reset()
        
        # 重置LSTM隐藏状态
        if self.use_lstm_memory:
            self.lstm_hidden = None

        skew_x = self.goal_x - self.odom_x
        skew_y = self.goal_y - self.odom_y

        dot = skew_x * 1 + skew_y * 0
        mag1 = math.sqrt(math.pow(skew_x, 2) + math.pow(skew_y, 2))
        mag2 = math.sqrt(math.pow(1, 2) + math.pow(0, 2))
        beta = math.acos(dot / (mag1 * mag2))

        if skew_y < 0:
            if skew_x < 0:
                beta = -beta
            else:
                beta = 0 - beta
        theta = beta - angle

        if theta > np.pi:
            theta = np.pi - theta
            theta = -np.pi - theta
        if theta < -np.pi:
            theta = -np.pi - theta
            theta = np.pi - theta

        min_laser = min(self.velodyne_data)
        four_dim_vector = self.get_four_dim_vector(distance, theta, min_laser)
        
        # 生成栅格地图
        grid_map = create_grid_map(
            self.velodyne_data, 
            [self.odom_x, self.odom_y, angle],
            [self.goal_x, self.goal_y],
            map_size=50,
            resolution=0.2
        )

        state = {
            'laser': np.array(laser_state).flatten(),
            'four_dim': four_dim_vector,
            'grid_map': grid_map,
            'action': np.array([0.0, 0.0]),
            'lstm_hidden': None
        }
        
        return state

    def change_goal(self):
        """根据模式设置目标位置"""
        if self.mode == 'fixed':
            # 固定终点模式：目标在右上方
            self.goal_x = self.fixed_goal_x
            self.goal_y = self.fixed_goal_y
        else:
            # 随机终点模式
            if self.use_curriculum:
                self.goal_x, self.goal_y = self.sample_goal_in_radius(self.training_radius)
            else:
                self.goal_x, self.goal_y = self.sample_goal_global()

    def random_box(self):
        """
        随机放置障碍物（已禁用）
        TD3 静态/动态环境使用固定障碍物布局，无需随机盒子
        """
        pass  # 禁用随机盒子，避免Gazebo警告

    def publish_markers(self, action):
        """Publish visual data in Rviz"""
        markerArray = MarkerArray()
        marker = Marker()
        marker.header.frame_id = "odom"
        marker.type = marker.CYLINDER
        marker.action = marker.ADD
        marker.scale.x = 0.1
        marker.scale.y = 0.1
        marker.scale.z = 0.01
        marker.color.a = 1.0
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.pose.orientation.w = 1.0
        marker.pose.position.x = self.goal_x
        marker.pose.position.y = self.goal_y
        marker.pose.position.z = 0

        markerArray.markers.append(marker)
        self.publisher.publish(markerArray)

        markerArray2 = MarkerArray()
        marker2 = Marker()
        marker2.header.frame_id = "odom"
        marker2.type = marker.CUBE
        marker2.action = marker.ADD
        marker2.scale.x = abs(action[0])
        marker2.scale.y = 0.1
        marker2.scale.z = 0.01
        marker2.color.a = 1.0
        marker2.color.r = 1.0
        marker2.color.g = 0.0
        marker2.color.b = 0.0
        marker2.pose.orientation.w = 1.0
        marker2.pose.position.x = 5
        marker2.pose.position.y = 0
        marker2.pose.position.z = 0

        markerArray2.markers.append(marker2)
        self.publisher2.publish(markerArray2)

        markerArray3 = MarkerArray()
        marker3 = Marker()
        marker3.header.frame_id = "odom"
        marker3.type = marker.CUBE
        marker3.action = marker.ADD
        marker3.scale.x = abs(action[1])
        marker3.scale.y = 0.1
        marker3.scale.z = 0.01
        marker3.color.a = 1.0
        marker3.color.r = 1.0
        marker3.color.g = 0.0
        marker3.color.b = 0.0
        marker3.pose.orientation.w = 1.0
        marker3.pose.position.x = 5
        marker3.pose.position.y = 0.2
        marker3.pose.position.z = 0

        markerArray3.markers.append(marker3)
        self.publisher3.publish(markerArray3)

    @staticmethod
    def observe_collision(laser_data):
        """Detect a collision from laser data"""
        min_laser = min(laser_data)
        if min_laser < COLLISION_DIST:
            return True, True, min_laser
        return False, False, min_laser

    def get_reward_HARF_unified(self, target, collision, action, min_laser, 
                                 distance_change, distance, initial_distance, theta, laser_data):
        """
        通用混合自适应奖励框架 (Unified HARF) - 修复版
        
        修复内容：
        1. 修复Reward Hacking问题：大幅降低过程奖励权重
        2. 引入明确的时间惩罚（Step Penalty）
        3. 确保终点奖励具有压倒性优势
        
        Args:
            target: 是否到达目标
            collision: 是否碰撞
            action: 动作 [v_linear, v_angular]
            min_laser: 最小激光距离
            distance_change: 距离变化（固定终点用）
            distance: 当前距离
            initial_distance: 初始距离（随机终点用）
            theta: 朝向角度
            laser_data: 激光雷达数据
        
        Returns:
            reward: 奖励值
        """
    	 
        # ========== 终止状态 ==========
        
        if target:
            return 100.0
        elif collision:
            return -70.0
        
        # ========== 1. 计算环境复杂度 ==========
        complexity = self.complexity_estimator.estimate_complexity(laser_data)
        
        # ========== 2. 智能进度奖励（权重降低）==========
        
        if self.mode == 'fixed':
            # 固定终点模式：距离变化奖励
            # 权重进一步降低：10.0 -> 2.0，防止累积奖励超过终点奖励
            R_progress = distance_change * 2.0
            
        else:  # random mode
            # 随机终点模式：完成度奖励
            if initial_distance > 0:
                completion_raw = 1 - (distance / initial_distance)
            else:
                completion_raw = 0.0

            # 允许机器人为绕障做短时后退/偏航，不让负完成度进入分数幂后产生 NaN
            completion = np.clip(completion_raw, 0.0, 1.0)
            
            # 原权重 70.0 -> 新权重 5.0
            R_completion = 5.0 * (completion ** 1.3)
            
            # 即时接近奖励
            # 原权重 2.5 -> 新权重 0.1
            if distance < 3.0:
                R_instant = (3.0 - distance) * 0.1
            else:
                R_instant = 0.0
            
            R_progress = R_completion + R_instant
        
        # ========== 3. 距离自适应朝向奖励（权重极低）==========
        # 仅作为微弱引导，防止主导刷分
        
        # 原权重 12-18 -> 新权重 0.1
        theta_norm = 1 - abs(theta) / np.pi
        R_heading = theta_norm * 0.1
        
        # ========== 4. 三维风险感知避障（权重降低）==========
        laser_array = np.array(laser_data)
        center_idx = len(laser_data) // 2
        
        # 4.1 目标方向障碍物检测
        angle_per_ray = np.pi / len(laser_data)
        target_ray_idx = int(center_idx + theta / angle_per_ray)
        target_ray_idx = np.clip(target_ray_idx, 0, len(laser_data) - 1)
        target_direction_dist = laser_array[target_ray_idx]
        
        # 4.2 运动方向风险
        v_linear = action[0]
        v_angular = action[1]
        
        front_range = 15
        front_lasers = laser_array[max(0, center_idx-front_range):
                                   min(len(laser_data), center_idx+front_range)]
        front_min = np.min(front_lasers)
        
        if v_linear > 0.1 and front_min < 0.8:
            direction_risk = (0.8 - front_min) / 0.8
        else:
            direction_risk = 0.0
        
        # 4.3 速度风险
        velocity_risk = abs(v_linear) * 0.3
        
        # 4.4 基础避障惩罚 (大幅降低)
        # 原权重 120/5.5/2.7 -> 新权重 20.0/2.0/1.0
        if min_laser < 0.35:
            base_penalty = 20.0
        elif min_laser < 0.5:
            base_penalty = (0.5 - min_laser) / 0.15 * 2.0
        elif min_laser < 1.0:
            base_penalty = (1.0 - min_laser) * 1.0
        else:
            base_penalty = 0.0
        
        # 4.5 综合风险系数
        complexity_factor = 0.6 + 0.8 * complexity
        total_risk_factor = complexity_factor * (1.0 + 0.4 * direction_risk + 0.2 * velocity_risk)
        
        P_obstacle = base_penalty * total_risk_factor
        
        # 4.6 目标方向阻塞惩罚
        if target_direction_dist < 1.2 and distance > 0.5:
            P_target_blocked = (1.2 - target_direction_dist) * 0.5  # 原2.8 -> 0.5
        else:
            P_target_blocked = 0.0
        
        P_obstacle_total = P_obstacle + P_target_blocked
        
        # ========== 5. 通道识别奖励（权重降低）==========
        front_mean = np.mean(front_lasers)
        
        if front_mean > min_laser + 0.4 and abs(theta) < np.pi/4:
            R_passage = 0.2  # 原2.2 -> 0.2
        else:
            R_passage = 0.0
        
        # ========== 6. 控制能量优化（权重降低）==========
        # 期望速度
        if complexity > 0.6:
            v_desired = 0.3
        elif distance < 1.0:
            v_desired = 0.3
        else:
            v_desired = 0.5
        
        # 速度匹配奖励
        if abs(v_linear - v_desired) < 0.15:
            R_velocity = 0.1  # 原0.6 -> 0.1
        else:
            R_velocity = -abs(v_linear - v_desired) * 0.1
        
        # 角速度惩罚
        P_angular = abs(v_angular) * 0.05  # 原~0.2 -> 0.05
        P_control = P_angular - R_velocity

        # 智能时间惩罚
        """
        #if min_laser < 0.8 and v_linear < 0.15:
        # 在障碍物附近停止 → 减少时间惩罚
        #    time_penalty = -0.01  # 从-0.1降到-0.01
        #else:
        #    time_penalty = -0.1
        """
        # ========== 总奖励组合 ==========
        # 引入显著的时间惩罚 (-0.1)，迫使快速完成
        reward = (R_progress           # 智能进度
                 + R_heading           # 微弱朝向引导
                 + R_passage           # 通道识别
                 - P_obstacle_total    # 风险避障
                 - P_control           # 控制优化
                 - 0.1)                # 步数惩罚 (Time Cost)

        if not np.isfinite(reward):
            print("⚠️  HARF奖励出现非有限值，已回退为 -50.0")
            reward = -50.0
        
        return reward
        
        #pass

        

    def get_reward_simple_new(self, target, collision, distance_change):
        """
        简化型奖励函数：目标奖励+碰撞惩罚+距离接近奖励
        """
        """
        if target:
            return 75.0
        if collision:
            return -50.0

        if distance_change > 0.2:
            distance_change = 0.0
        elif distance_change < -0.2:
            distance_change = 0.0

        # 距离接近为正奖励，否则为负
        distance_reward = distance_change * 2.0

        # 时间惩罚
        time_penalty = -0.1
        
        return distance_reward + time_penalty
        """
        pass
