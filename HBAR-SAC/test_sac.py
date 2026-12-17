#!/usr/bin/env python3
"""Evaluate one SAC checkpoint in the static or dynamic Gazebo world."""

import argparse
import math
import os
import time

import numpy as np
import rospy

from sac_lstm import SACWithLSTM
from velodyne_env_sac import GazeboEnv


def build_network():
    return SACWithLSTM(
        laser_dim=20,
        four_dim=4,
        action_dim=2,
        hidden_dim=256,
        lstm_output_dim=64,
        map_height=50,
        map_width=50,
        lr=3e-4,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        automatic_entropy_tuning=True,
    )


def evaluate(network, env, episodes, max_steps):
    rewards = []
    steps = []
    path_lengths = []
    successes = 0
    collisions = 0
    timeouts = 0

    for episode in range(episodes):
        state = env.reset()
        done = False
        target = False
        collision = False
        episode_reward = 0.0
        episode_steps = 0
        path_length = 0.0
        last_x, last_y = env.odom_x, env.odom_y

        while not done and episode_steps < max_steps and not rospy.is_shutdown():
            action, new_hidden = network.get_action(state, evaluate=True)
            if env.use_lstm_memory:
                env.lstm_hidden = new_hidden

            state, reward, done, target, step_collision = env.step(action)
            current_x, current_y = env.odom_x, env.odom_y
            path_length += math.hypot(current_x - last_x, current_y - last_y)
            last_x, last_y = current_x, current_y
            collision = collision or step_collision
            episode_reward += reward
            episode_steps += 1

        if collision:
            result = "collision"
            collisions += 1
        elif done and target:
            result = "success"
            successes += 1
        else:
            result = "timeout"
            timeouts += 1

        rewards.append(episode_reward)
        steps.append(episode_steps)
        path_lengths.append(path_length)
        print(
            f"Episode {episode + 1}/{episodes}: {result}, "
            f"steps={episode_steps}, reward={episode_reward:.2f}, "
            f"path={path_length:.2f} m"
        )

    if not rewards:
        return

    print("\n" + "=" * 70)
    print("SAC evaluation summary")
    print("=" * 70)
    print(f"Episodes: {len(rewards)}")
    print(f"Average reward: {np.mean(rewards):.2f} (Std: {np.std(rewards):.2f})")
    print(f"Average steps: {np.mean(steps):.2f} (Std: {np.std(steps):.2f})")
    print(f"Success rate: {successes / len(rewards):.2%}")
    print(f"Collision rate: {collisions / len(rewards):.2%}")
    print(f"Timeout rate: {timeouts / len(rewards):.2%}")
    print(f"Average path length: {np.mean(path_lengths):.2f} m")
    print("=" * 70)


def main(args):
    launch_file = "SAC_Dynamic.launch" if args.dynamic else "SAC_world.launch"
    mode = "random" if args.random_goal else "fixed"
    network = build_network()
    model_prefix = args.prefix or (
        "SAC_velodyne_dynamic_fixed_best"
        if args.dynamic
        else "SAC_velodyne_fixed_best"
    )
    network.load(model_prefix, os.path.abspath(args.model_dir))

    env = GazeboEnv(
        launch_file,
        environment_dim=20,
        training_radius=10.0,
        mode=mode,
        use_curriculum=False,
        use_lstm_memory=args.use_lstm_memory,
    )
    time.sleep(5)
    evaluate(network, env, args.episodes, args.max_steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SAC checkpoint evaluation")
    parser.add_argument("--model_dir", required=True, help="directory containing SAC checkpoint files")
    parser.add_argument("--prefix", default="", help="checkpoint prefix before _policy.pth")
    parser.add_argument("--dynamic", action="store_true", help="use SAC_Dynamic.launch")
    parser.add_argument("--random_goal", action="store_true", help="sample a random goal")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--use_lstm_memory", action="store_true")
    main(parser.parse_args())
