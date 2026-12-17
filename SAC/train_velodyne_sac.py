import os
import time
import argparse
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from replay_buffer import ReplayBuffer
from hierarchical_replay_buffer import HierarchicalReplayBuffer
from velodyne_env_sac import GazeboEnv
from sac_lstm import SACWithLSTM


def adjust_alpha_bounds(network, performance_history):
    """
    根据性能历史调整α的裁剪边界（性能感知机制）
    
    Args:
        network: SAC网络
        performance_history: 最近N个episodes的性能统计
            格式: [(success_rate, collision_rate, avg_reward), ...]
    """
    if len(performance_history) < 10:
        return  # 数据不足，使用默认边界
    
    # 提取最近10个episodes的成功率
    recent_success_rates = [p[0] for p in performance_history[-10:]]
    current_success_rate = recent_success_rates[-1]
    
    # 计算成功率趋势
    if len(performance_history) >= 20:
        old_success_rate = performance_history[-20][0]
        success_rate_improvement = current_success_rate - old_success_rate
    else:
        success_rate_improvement = 0.05  # 默认有提升
    
    # 计算成功率波动
    success_rate_std = np.std(recent_success_rates)
    
    # 判断性能状态并调整α边界
    if success_rate_improvement < 0.02:
        # 状态1：性能停滞
        print("⚠️  性能停滞检测 - 增加探索")
        network.set_alpha_bounds(alpha_min=0.05, alpha_max=0.5)
        
    elif success_rate_std > 0.15:
        # 状态2：性能波动
        print("⚠️  性能波动检测 - 稳定训练")
        network.set_alpha_bounds(alpha_min=0.08, alpha_max=0.3)
        
    elif current_success_rate > 0.75:
        # 状态3：性能良好
        print("✅ 性能良好 - 减少探索")
        network.set_alpha_bounds(alpha_min=0.05, alpha_max=0.25)
        
    else:
        # 默认状态：正常训练
        network.set_alpha_bounds(alpha_min=0.05, alpha_max=0.4)


def evaluate(network, env, epoch, eval_episodes=10, best_reward=float('-inf')):
    """
    评估函数，用于定期评估当前策略的性能
    新增指标：路径长度、平均成功时间
    """
    avg_reward = 0.0
    collision_count = 0
    success_count = 0
    timeout_count = 0
    total_steps = 0
    
    # 新增指标
    total_path_length = 0.0
    success_path_lengths = []
    success_times = []
    
    print("\n" + "=" * 70)
    print(f"📊 Epoch {epoch} 评估开始 (共 {eval_episodes} 个回合)")
    print("=" * 70)
    
    for ep in range(eval_episodes):
        count = 0
        state = env.reset()
        done = False
        episode_reward = 0
        
        # 记录路径
        path_length = 0.0
        last_x, last_y = env.odom_x, env.odom_y
        
        collision_flag = False
        while not done and count < 501:
            action, new_hidden = network.get_action(state, evaluate=True)
            if env.use_lstm_memory:
                env.lstm_hidden = new_hidden
            state, reward, done, target, collision = env.step(action)
            
            # 计算路径长度
            current_x, current_y = env.odom_x, env.odom_y
            path_length += np.sqrt((current_x - last_x)**2 + (current_y - last_y)**2)
            last_x, last_y = current_x, current_y
            
            if collision:
                collision_flag = True
            episode_reward += reward
            count += 1
            
        total_steps += count
        avg_reward += episode_reward
        total_path_length += path_length
        
        # 判断回合结果（优先级：碰撞 > 成功 > 超时）
        if collision_flag:
            result = "✗ 碰撞"
            collision_count += 1
        elif done and target:
            result = "✓ 成功"
            success_count += 1
            success_path_lengths.append(path_length)
            success_times.append(count * 0.1)  # 每步0.1秒
        else:
            result = "⊙ 超时"
            timeout_count += 1
        
        print(f"  评估 {ep+1}/{eval_episodes}: {result} | 步数: {count:3d} | 奖励: {episode_reward:8.2f}")
    
    # 计算统计数据
    avg_reward /= eval_episodes
    avg_steps = total_steps / eval_episodes
    success_rate = success_count / eval_episodes
    collision_rate = collision_count / eval_episodes
    timeout_rate = timeout_count / eval_episodes
    avg_path_length = total_path_length / eval_episodes
    
    # 新增指标
    avg_success_path_length = np.mean(success_path_lengths) if success_path_lengths else 0.0
    avg_success_time = np.mean(success_times) if success_times else 0.0
    
    # 判断是否是最佳模型
    is_best = avg_reward > best_reward
    
    print("-" * 70)
    print(f"📈 评估统计:")
    print(f"  平均奖励: {avg_reward:8.2f} {'🌟 [新最佳!]' if is_best else f'(最佳: {best_reward:.2f})'}")
    print(f"  平均步数: {avg_steps:8.2f}")
    print(f"  成功率:   {success_rate:7.1%} ({success_count}/{eval_episodes})")
    print(f"  碰撞率:   {collision_rate:7.1%} ({collision_count}/{eval_episodes})")
    print(f"  超时率:   {timeout_rate:7.1%} ({timeout_count}/{eval_episodes})")
    print(f"\n📏 路径指标:")
    print(f"  平均路径长度: {avg_path_length:6.2f} m")
    if success_count > 0:
        print(f"  成功路径长度: {avg_success_path_length:6.2f} m")
        print(f"  平均成功时间: {avg_success_time:6.2f} s")
    print("=" * 70 + "\n")
    
    return avg_reward, collision_rate, success_rate, is_best, avg_path_length, avg_success_time


def get_static_training_profile(args):
    mode_suffix = "fixed" if args.mode == 'fixed' else "random"
    use_curriculum = args.use_curriculum and (args.mode == 'random')

    profile = {
        "launch_file": "SAC_world.launch",
        "mode_suffix": mode_suffix,
        "file_name": f"SAC_velodyne_{mode_suffix}",
        "writer_comment": f"_SAC_{mode_suffix}",
        "use_curriculum": use_curriculum,
        "initial_radius": 2.5,
        "max_radius": 12.0,
        "radius_increment": 1.0,
        "success_threshold": 0.7,
        "warm_start_model_name": "SAC_velodyne_fixed_best",
    }

    if args.mode == 'fixed':
        profile["use_curriculum"] = False

    return profile


def resolve_mode_model_dir(base_dir, mode_suffix):
    normalized_dir = os.path.normpath(base_dir)
    if os.path.basename(normalized_dir) in ("fixed", "random"):
        return normalized_dir
    return os.path.join(normalized_dir, mode_suffix)


def main(args):
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    profile = get_static_training_profile(args)
    
    # 创建保存目录
    if not os.path.exists("./results"):
        os.makedirs("./results")
    
    # 设置文件名
    mode_suffix = profile["mode_suffix"]
    file_name = profile["file_name"]
    model_dir = resolve_mode_model_dir(args.model_dir, mode_suffix)
    fixed_model_dir = resolve_mode_model_dir(args.model_dir, "fixed")
    if args.save_model and not os.path.exists(model_dir):
        os.makedirs(model_dir)
    
    # 创建TensorBoard writer
    writer = SummaryWriter(comment=profile["writer_comment"])
    
    # 环境参数
    environment_dim = 20  # 激光雷达数据维度
    laser_dim = environment_dim
    four_dim = 4  # DG, DO, AO, MA
    action_dim = 2  # 线速度和角速度
    
    # 课程学习参数（仅在random模式下使用）
    initial_radius = profile["initial_radius"]
    max_radius = profile["max_radius"]
    radius_increment = profile["radius_increment"]
    success_threshold = profile["success_threshold"]
    current_radius = initial_radius
    
    # 创建环境
    use_curriculum = profile["use_curriculum"]
    env = GazeboEnv(
        profile["launch_file"],
        environment_dim, 
        training_radius=current_radius,
        mode=args.mode,
        use_curriculum=use_curriculum,
        use_lstm_memory=args.use_lstm_memory
    )
    time.sleep(5)
    
    # 创建SAC网络（带性能感知α裁剪）
    network = SACWithLSTM(
        laser_dim=laser_dim,
        four_dim=four_dim,
        action_dim=action_dim,
        hidden_dim=args.hidden_dim,
        lstm_output_dim=64,
        map_height=50,
        map_width=50,
        lr=args.lr,
        gamma=args.gamma,
        tau=args.tau,
        alpha=args.alpha,
        automatic_entropy_tuning=args.automatic_entropy_tuning,
        alpha_clip_enabled=args.use_alpha_clip,
        alpha_min=args.alpha_min_default,
        alpha_max=args.alpha_max_default
    )
    
    # 创建经验回放缓冲区（支持分层HR）
    if args.use_hierarchical_buffer:
        replay_buffer = HierarchicalReplayBuffer(
            buffer_size=args.buffer_size,
            reward_threshold_high=args.reward_threshold_high,
            reward_threshold_low=args.reward_threshold_low,
            max_training_steps=args.max_timesteps,
            random_seed=args.seed
        )
        print("✅ 使用分层动态经验回放缓冲区 (HR - 优化版)")
    else:
        replay_buffer = ReplayBuffer(args.buffer_size, args.seed)
        print("✅ 使用标准经验回放缓冲区")
    
    # 加载模型（如果指定）
    # 初始化训练状态变量
    start_episode = 0
    start_timestep = 0
    start_epoch = 1
    evaluations = []
    episode_rewards = []
    episode_steps_list = []
    episode_results = []
    best_reward = float('-inf')
    model_init_desc = "随机初始化"
    
    if args.load_model:
        checkpoint_path = os.path.join(model_dir, f"{file_name}_checkpoint.pth")
        
        if os.path.exists(checkpoint_path):
            try:
                print(f"🔄 加载检查点: {checkpoint_path}")
                checkpoint = torch.load(checkpoint_path)
                
                # 1. 恢复训练进度
                start_episode = checkpoint['episode']
                start_timestep = checkpoint['timestep']
                start_epoch = checkpoint['epoch']
                best_reward = checkpoint['best_reward']
                
                # 2. 恢复网络权重
                network.critic.load_state_dict(checkpoint['critic_state_dict'])
                network.policy.load_state_dict(checkpoint['policy_state_dict'])
                network.critic_target.load_state_dict(checkpoint['critic_target_state_dict'])
                
                # 3. 恢复优化器状态
                network.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
                network.policy_optimizer.load_state_dict(checkpoint['policy_optimizer_state_dict'])
                
                # 4. 恢复熵参数（α已在网络权重中，这里恢复优化器）
                if network.automatic_entropy_tuning and checkpoint.get('alpha_optimizer_state_dict') is not None:
                    network.alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer_state_dict'])
                
                # 5. 恢复统计数据
                episode_rewards = checkpoint.get('episode_rewards', [])
                episode_steps_list = checkpoint.get('episode_steps_list', [])
                episode_results = checkpoint.get('episode_results', [])
                evaluations = checkpoint.get('evaluations', [])
                
                print(f"✅ 断点续训成功！")
                print(f"   - 起始Episode: {start_episode}")
                print(f"   - 起始步数: {start_timestep}")
                print(f"   - 起始Epoch: {start_epoch}")
                print(f"   - 最佳奖励: {best_reward:.2f}")
                print("   - 回放缓冲区: 不从磁盘恢复（已禁用持久化）")
                model_init_desc = f"{args.mode}链路检查点续训"
                
            except Exception as e:
                print(f"⚠️  检查点加载失败: {e}")
                if args.mode == 'random':
                    try:
                        network.load(profile["warm_start_model_name"], fixed_model_dir)
                        model_init_desc = "fixed最佳模型热启动random训练"
                        print(f"🔄 未能恢复random检查点，改为加载 {fixed_model_dir}/{profile['warm_start_model_name']}_*.pth")
                    except Exception as warm_start_error:
                        print(f"⚠️  热启动加载失败: {warm_start_error}")
                        print(f"   使用随机初始化重新开始训练")
                else:
                    print(f"   使用随机初始化重新开始训练")
                start_episode = 0
                start_timestep = 0
                start_epoch = 1
                best_reward = float('-inf')
        else:
            if args.mode == 'random':
                try:
                    network.load(profile["warm_start_model_name"], fixed_model_dir)
                    model_init_desc = "fixed最佳模型热启动random训练"
                    print(f"🔄 未找到random检查点，加载 {fixed_model_dir}/{profile['warm_start_model_name']}_*.pth 作为初始化")
                    print("✅ 热启动模型加载成功！")
                except Exception as warm_start_error:
                    print(f"⚠️  未找到random检查点，且热启动加载失败: {warm_start_error}")
                    print(f"ℹ️  首次训练，使用随机初始化参数")
            else:
                print(f"ℹ️  首次训练，使用随机初始化参数")
    
    # 训练参数（使用加载的值或默认值）
    timestep = start_timestep
    episode_num = start_episode
    epoch = start_epoch
    timesteps_since_eval = 0
    done = True
    
    # Episode统计
    episodes_per_epoch = args.episodes_per_epoch
    # episode_rewards, episode_steps_list, episode_results 已在上面初始化
    
    # 性能历史记录（用于性能感知α裁剪）
    performance_history = []
    
    # 训练频率控制
    train_counter = 0  # 用于控制训练频率
    total_train_times = 0  # 统计总训练次数
    
    print("\n" + "=" * 70)
    print("🚀 开始训练 SAC 算法")
    print("=" * 70)
    print(f"训练模式:     {args.mode}")
    print(f"环境文件:     {profile['launch_file']}")
    print(f"模型前缀:     {file_name}")
    print(f"模型目录:     {model_dir}")
    print(f"初始化方式:   {model_init_desc}")
    if args.mode == 'random':
        print(f"课程学习:     {'✓ 开启' if use_curriculum else '✗ 关闭'}")
        if use_curriculum:
            print(f"初始训练半径: {current_radius:.2f} 米")
    print(f"每Epoch回合数: {episodes_per_epoch}")
    print(f"评估回合数:   {args.eval_episodes}")
    print(f"最大训练步数: {args.max_timesteps}")
    print(f"训练频率:     每 {args.train_freq} 步训练 {args.train_times} 次")
    print("=" * 70 + "\n")
    
    # 初始模型评估
    if args.initial_eval:
        print("🔍 进行初始模型评估...")
        initial_reward, initial_col, initial_success, _, _, _ = evaluate(
            network=network, env=env, epoch=0, 
            eval_episodes=args.eval_episodes, best_reward=best_reward
        )
        print(f"📊 初始模型性能 - 平均奖励: {initial_reward:.2f}, 成功率: {initial_success:.1%}, 碰撞率: {initial_col:.1%}\n")
    
    # 主训练循环
    print(f"{'Episode':<8} | {'步数':<6} | {'奖励':<10} | {'结果':<8} | {'总步数':<10} | {'缓冲区':<10} | {'训练次数':<10}")
    print("-" * 90)
    print("⏳ 训练中... (Episode进行中)")
    import sys
    sys.stdout.flush()
    
    while timestep < args.max_timesteps:
        # 回合结束时
        if done:
            # 训练网络
            if timestep != 0:
                # 判断回合结果（优先级：碰撞 > 成功 > 超时）
                if collision:
                    result = "✗ 碰撞"
                    episode_results.append('collision')
                elif target:
                    result = "✓ 成功"
                    episode_results.append('success')
                else:
                    result = "⊙ 超时"
                    episode_results.append('timeout')
                    # 调试输出：记录超时的详细信息
                    if episode_timesteps < 100:
                        print(f"\n⚠️  短时超时 - 步数:{episode_timesteps}, target:{target}, collision:{collision}, 奖励:{episode_reward:.2f}")
                
                episode_rewards.append(episode_reward)
                episode_steps_list.append(episode_timesteps)
                
                # 清除进度行并输出Episode信息
                print(f"\r{episode_num:<8} | {episode_timesteps:<6} | {episode_reward:>9.2f} | {result:<8} | {timestep:<10} | {replay_buffer.size():<10} | {total_train_times:<10}")
                
                # 优化：不在Episode结束时训练，改为在step时按频率训练
                # 这里不再训练，训练逻辑移到下面的step循环中
                
                # 记录Episode统计到TensorBoard
                writer.add_scalar('Episode/Reward', episode_reward, episode_num)
                writer.add_scalar('Episode/Steps', episode_timesteps, episode_num)
                writer.add_scalar('Episode/Train_Times', total_train_times, episode_num)
            
            # 每隔一定数量的Episode进行一次评估（Epoch）
            if episode_num > 0 and episode_num % episodes_per_epoch == 0:
                # 计算本Epoch的统计信息
                epoch_avg_reward = np.mean(episode_rewards[-episodes_per_epoch:])
                epoch_avg_steps = np.mean(episode_steps_list[-episodes_per_epoch:])
                recent_results = episode_results[-episodes_per_epoch:]
                epoch_success_rate = recent_results.count('success') / len(recent_results)
                epoch_collision_rate = recent_results.count('collision') / len(recent_results)
                
                print("\n" + "=" * 90)
                print(f"\n📈 本Epoch统计 (Episode {episode_num-episodes_per_epoch+1}-{episode_num}):")
                print(f"  平均奖励: {epoch_avg_reward:8.2f} | 平均步数: {epoch_avg_steps:6.1f}")
                print(f"  成功率: {epoch_success_rate:6.1%} | 碰撞率: {epoch_collision_rate:6.1%}")
                print("=" * 90)
                
                # 进行评估
                avg_reward, avg_col, target_rate, is_best, avg_path_len, avg_success_time = evaluate(
                    network=network, env=env, epoch=epoch, 
                    eval_episodes=args.eval_episodes, best_reward=best_reward
                )
                evaluations.append(avg_reward)
                
                # 记录性能历史（用于性能感知α裁剪）
                performance_history.append((target_rate, avg_col, avg_reward))
                if len(performance_history) > 50:
                    performance_history.pop(0)
                
                # 调整α边界（每10个episodes）
                if args.use_alpha_clip and len(performance_history) >= 10:
                    adjust_alpha_bounds(network, performance_history)
                
                # 记录到TensorBoard
                writer.add_scalar('Eval/Average_Reward', avg_reward, episode_num)
                writer.add_scalar('Eval/Collision_Rate', avg_col, episode_num)
                writer.add_scalar('Eval/Success_Rate', target_rate, episode_num)
                writer.add_scalar('Eval/Avg_Path_Length', avg_path_len, episode_num)
                writer.add_scalar('Eval/Avg_Success_Time', avg_success_time, episode_num)
                writer.add_scalar('Epoch/Training_Avg_Reward', epoch_avg_reward, epoch)
                writer.add_scalar('Epoch/Training_Success_Rate', epoch_success_rate, epoch)
                print(
                    f"📌 Epoch {epoch} 奖励对比 | 训练平均奖励: {epoch_avg_reward:.2f} | "
                    f"评估平均奖励: {avg_reward:.2f}"
                )
                
                # 如果使用HR缓冲区，输出统计信息
                if args.use_hierarchical_buffer and episode_num % 50 == 0:
                    stats = replay_buffer.get_buffer_stats()
                    print(f"\n📊 HR缓冲区统计:")
                    print(f"  总经验: {stats['total']}")
                    print(f"  优质: {stats['high_quality']} ({stats['high_ratio']*100:.1f}%)")
                    print(f"  中等: {stats['medium_quality']} ({stats['medium_ratio']*100:.1f}%)")
                    print(f"  劣质: {stats['low_quality']} ({stats['low_ratio']*100:.1f}%)")
                    print(f"  采样权重: H={stats['sampling_weight_high']:.2f}, M={stats['sampling_weight_medium']:.2f}, L={stats['sampling_weight_low']:.2f}")
                    print(f"  训练进度: {stats['training_progress']*100:.1f}%")
                    print(f"  动态阈值: H>={stats['dynamic_threshold_high']:.1f}, L<{stats['dynamic_threshold_low']:.1f}\n")
                
                # 根据评估结果决定是否保存模型
                if args.save_model:
                    # 1. 保存最佳模型（仅网络权重，用于测试）
                    if is_best:
                        best_reward = avg_reward
                        print(f"💾 保存最佳模型 (奖励: {avg_reward:.2f})")
                        network.save(file_name + "_best", directory=model_dir)
                    
                    # 2. 保存完整检查点（用于断点续训）
                    checkpoint = {
                        # 训练进度
                        'episode': episode_num,
                        'timestep': timestep,
                        'epoch': epoch,
                        'best_reward': best_reward,
                        
                        # 网络权重
                        'critic_state_dict': network.critic.state_dict(),
                        'policy_state_dict': network.policy.state_dict(),
                        'critic_target_state_dict': network.critic_target.state_dict(),
                        
                        # 优化器状态
                        'critic_optimizer_state_dict': network.critic_optimizer.state_dict(),
                        'policy_optimizer_state_dict': network.policy_optimizer.state_dict(),
                        
                        # 熵参数优化器（α本身已在policy网络中）
                        'alpha_optimizer_state_dict': network.alpha_optimizer.state_dict() if network.automatic_entropy_tuning else None,
                        
                        # 统计数据
                        'episode_rewards': episode_rewards,
                        'episode_steps_list': episode_steps_list,
                        'episode_results': episode_results,
                        'evaluations': evaluations,
                    }
                    
                    checkpoint_path = os.path.join(model_dir, f"{file_name}_checkpoint.pth")
                    torch.save(checkpoint, checkpoint_path)
                    
                    print(f"💾 保存完整检查点：Episode {episode_num}, 步数 {timestep}")
                    
                    # 保存评估结果
                    np.save("./results/%s" % file_name, evaluations)
                
                epoch += 1
                
                # 课程学习：根据表现扩大训练半径
                if use_curriculum and avg_col < 0.1 and target_rate >= success_threshold:
                    if current_radius < max_radius:
                        current_radius = min(current_radius + radius_increment, max_radius)
                        print(f"\n🎓 课程学习升级！新训练半径: {current_radius:.2f} 米\n")
                        
                        # 更新环境
                        del env
                        env = GazeboEnv(
                            profile["launch_file"],
                            environment_dim, 
                            training_radius=current_radius,
                            mode=args.mode,
                            use_curriculum=use_curriculum,
                            use_lstm_memory=args.use_lstm_memory
                        )
                        time.sleep(3)
                        
                        # 清空经验回放缓冲区
                        replay_buffer.clear()
                
                print(f"\n{'Episode':<8} | {'步数':<6} | {'奖励':<10} | {'结果':<8} | {'总步数':<10} | {'缓冲区':<10} | {'训练次数':<10}")
                print("-" * 90)
            
            # 重置环境
            state = env.reset()
            done = False
            episode_reward = 0
            episode_timesteps = 0
            episode_num += 1
            target = False
            collision = False  # 确保每回合都初始化，防止未定义引用
        
        # 选择动作（移除高斯噪声，SAC自带探索）
        if replay_buffer.size() < args.batch_size:
            # 预热阶段：随机动作
            action = np.random.uniform([0, -1], [1, 1], size=action_dim)
        else:
            # 正常训练：直接使用SAC策略（无需额外噪声）
            action, new_hidden = network.get_action(state, evaluate=False)
            if env.use_lstm_memory:
                env.lstm_hidden = new_hidden
        
        # 执行动作
        next_state, reward, done, target, step_collision = env.step(action)
        
        # 记录是否发生碰撞
        if step_collision:
            collision = True
        
        # 调试：检测异常情况
        if done and not target and not step_collision and episode_timesteps < 50:
            print(f"\n⚠️  警告：短时Episode异常结束 - 步数:{episode_timesteps}, done:{done}, target:{target}, step_collision:{step_collision}, collision累积:{collision}")
        
        # 处理done标志
        done_bool = 0 if episode_timesteps + 1 == args.max_ep else int(done)
        done = 1 if episode_timesteps + 1 == args.max_ep else int(done)
        
        episode_reward += reward
        
        # 存储经验
        replay_buffer.add(state, action, reward, done_bool, next_state)
        
        # 更新状态和计数器
        state = next_state
        episode_timesteps += 1
        timestep += 1
        timesteps_since_eval += 1
        train_counter += 1
        
        # 优化：每N步训练M次（降低训练频率）
        if train_counter >= args.train_freq and replay_buffer.size() >= args.batch_size:
            # 更新HR缓冲区的训练进度
            if args.use_hierarchical_buffer:
                replay_buffer.update_training_progress(timestep)
            
            for _ in range(args.train_times):
                q_loss, policy_loss, alpha_loss, alpha_value = network.train(
                    replay_buffer, args.batch_size
                )
                total_train_times += 1
                
                # 记录到TensorBoard（只记录最后一次）
                if _ == args.train_times - 1:
                    writer.add_scalar('Loss/Q_loss', q_loss, timestep)
                    writer.add_scalar('Loss/Policy_loss', policy_loss, timestep)
                    writer.add_scalar('Loss/Alpha_loss', alpha_loss, timestep)
                    writer.add_scalar('Alpha/value', alpha_value, timestep)
            
            train_counter = 0  # 重置计数器
        
        # 每隔一定步数显示进度（Episode内）
        if episode_timesteps % 50 == 0:
            print(f"\r⏳ Episode {episode_num} 进行中... 步数: {episode_timesteps}, 当前奖励: {episode_reward:.2f}", end='', flush=True)
    
    # 训练结束后的最终评估
    print("\n" + "=" * 70)
    print("🏁 训练完成！进行最终评估...")
    print("=" * 70)
    final_reward, final_col, final_target_rate, _, final_path_len, final_success_time = evaluate(
        network=network, env=env, epoch=epoch, 
        eval_episodes=args.eval_episodes, best_reward=best_reward
    )
    evaluations.append(final_reward)
    
    # 保存最终模型
    if args.save_model:
        network.save(file_name + "_final", directory=model_dir)
        np.save("./results/%s" % file_name, evaluations)
        print(f"💾 保存最终模型")
    
    # 训练总结
    print("\n" + "=" * 70)
    print("📊 训练总结")
    print("=" * 70)
    print(f"总Episode数:  {episode_num}")
    print(f"总训练步数:  {timestep}")
    print(f"总Epoch数:    {epoch}")
    print(f"最佳平均奖励: {best_reward:.2f}")
    print(f"最终平均奖励: {final_reward:.2f}")
    print(f"最终成功率:  {final_target_rate:.2%}")
    print(f"最终碰撞率:  {final_col:.2%}")
    print("=" * 70)
    
    writer.close()
    print("\n✅ 训练完成！所有结果已保存。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='SAC训练脚本 - 机器人导航')
    
    # 训练模式
    parser.add_argument('--mode', type=str, default='random', choices=['fixed', 'random'],
                        help='训练模式: fixed (固定终点) 或 random (随机终点)')
    parser.add_argument('--use_curriculum', action='store_true', default=True,
                        help='是否使用课程学习 (仅在random模式下有效)')
    
    # 网络参数
    parser.add_argument('--hidden_dim', type=int, default=256,
                        help='隐藏层维度')
    parser.add_argument('--lr', type=float, default=3e-4,
                        help='学习率')
    parser.add_argument('--gamma', type=float, default=0.99,
                        help='折扣因子:使重视长期累积奖励（Gₜ = rₜ + γ·rₜ₊₁ + γ²·rₜ₊₂ + γ³·rₜ₊₃ + ...）')
    parser.add_argument('--tau', type=float, default=0.005,
                        help='软更新系数')
    parser.add_argument('--alpha', type=float, default=0.2,
                        help='初始熵参数')
    parser.add_argument('--automatic_entropy_tuning', action='store_true', default=True,
                        help='是否自动调整熵参数α')
    
    # 训练参数
    parser.add_argument('--max_timesteps', type=int, default=2500000,
                        help='最大训练步数')
    parser.add_argument('--max_ep', type=int, default=500,
                        help='每个回合的最大步数')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='批次大小')
    parser.add_argument('--buffer_size', type=int, default=500000,
                        help='经验回放缓冲区大小')
    
    # 性能感知α裁剪参数
    parser.add_argument('--use_alpha_clip', action='store_true', default=True,
                        help='是否使用性能感知的α裁剪')
    parser.add_argument('--alpha_min_default', type=float, default=0.05,
                        help='α的默认最小值')
    parser.add_argument('--alpha_max_default', type=float, default=0.2,
                        help='α的默认最大值')
    
    # 分层经验回放参数
    parser.add_argument('--use_hierarchical_buffer', action='store_true', default=False,
                        help='是否使用分层动态经验回放')
    parser.add_argument('--reward_threshold_high', type=float, default=1.0,
                        help='高质量经验的奖励阈值')
    parser.add_argument('--reward_threshold_low', type=float, default=-0.2,
                        help='低质量经验的奖励阈值')
    
    # 评估参数
    parser.add_argument('--episodes_per_epoch', type=int, default=50,
                        help='每个Epoch包含的Episode数量')
    parser.add_argument('--eval_episodes', type=int, default=10,
                        help='评估回合数')
    
    # 训练频率参数
    parser.add_argument('--train_freq', type=int, default=1,
                        help='每N步进行一次训练')
    parser.add_argument('--train_times', type=int, default=1,
                        help='每次训练M轮')
    
    # 其他参数
    parser.add_argument('--seed', type=int, default=0,
                        help='随机种子')
    parser.add_argument('--save_model', action='store_true', default=True,
                        help='是否保存模型')
    parser.add_argument('--load_model', action='store_true', default=True,
                        help='是否加载已有模型')
    parser.add_argument('--model_dir', type=str, default='./pytorch_models',
                        help='静态模型根目录；脚本会自动使用其中的 fixed/random 子目录')
    parser.add_argument('--initial_eval', action='store_true', default=False,
                        help='是否在训练前进行初始模型评估')
    parser.add_argument('--use_lstm_memory', action='store_true', default=True,
                        help='是否启用LSTM跨时间步记忆功能')
    
    args = parser.parse_args()
    
    main(args)
