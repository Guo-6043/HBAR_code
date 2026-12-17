# SAC Navigation Reproduction Code

This directory contains the code and Gazebo resources needed to reproduce the
SAC navigation experiments described in the accompanying manuscript. It keeps
the SAC implementation, the HARF reward shaping, entropy clipping, hierarchical
replay buffer, static and dynamic environments, and the Velodyne simulation
plugin used by the robot model.

Before submission, replace the placeholder maintainer entry in
`catkin_ws/src/multi_robot_scenario/package.xml` with the submitting author's
name and email.

The repository includes the training logs and static/dynamic test result
spreadsheets under `log/`. It does not include trained weights, replay buffers,
or TensorBoard event files. The SAC loader expects the six files produced by
`SACWithLSTM.save()` for a checkpoint: critic, critic optimizer, policy, policy
optimizer, log alpha, and alpha optimizer. These files can be supplied
separately when reproducing the reported evaluation numbers.

## Experimental Data

`log/train/static/` and `log/train/dynamic/` contain the per-algorithm training
logs for the static and dynamic environments. `log/test/Static_test_result.xls`
and `log/test/Dynamic_test_result.xls` contain the corresponding test result
tables. The training logs record the run output; the spreadsheets summarize
the evaluation results.

## Requirements

- Ubuntu with ROS Noetic and Gazebo Classic
- Python 3 with PyTorch, NumPy, SciPy, `numpy-quaternion`, TensorBoard, and
  `tqdm` (see `SAC/requirements.txt`)
- ROS packages `gazebo_ros`, `gazebo_plugins`, `xacro`,
  `robot_state_publisher`, and `joint_state_publisher`

Install the Python dependencies in the environment used by ROS, then build
the included workspace:

```bash
cd PeerJ_HBAR_code
python3 -m pip install -r SAC/requirements.txt
cd catkin_ws
source /opt/ros/noetic/setup.bash
catkin_make
source devel/setup.bash
```

The package includes the two Gazebo model directories referenced by the world
files. The Velodyne description and laser plugin are redistributed under their
original BSD license in `catkin_ws/src/velodyne_simulator/LICENSE`.

## Run The Environments

Start ROS in one terminal, then start one environment in another terminal:

```bash
roscore
cd PeerJ_HBAR_code/catkin_ws
source devel/setup.bash
roslaunch multi_robot_scenario SAC_world.launch
```

For the dynamic experiment use:

```bash
roslaunch multi_robot_scenario SAC_Dynamic.launch
```

`SAC_Dynamic.launch` starts the three obstacle controller. The enabled
obstacles and their trajectories are defined at the bottom of
`catkin_ws/src/multi_robot_scenario/scripts/dynamic_obstacle_controller.py`.

## Train SAC

In a terminal where the ROS workspace and Python environment are sourced:

```bash
cd PeerJ_HBAR_code/SAC
bash run_train_fixed.sh
bash run_train_random_curriculum.sh
bash run_train_dynamic_fixed.sh
```

The first command trains the fixed start and fixed goal experiment. The second
trains the random goal experiment with curriculum learning. The third starts
dynamic obstacle training from the static fixed-goal checkpoint. The scripts
write checkpoints under `SAC/pytorch_models/` or
`SAC/pytorch_models_dynamic/`; these paths are ignored by version control.

To run the Python entry points directly, use the corresponding files
`train_velodyne_sac.py` and `train_dynamic_velodyne_sac.py`.

## Evaluate One SAC Checkpoint

Keep the appropriate launch file running and execute the test entry point from
the SAC directory:

```bash
cd PeerJ_HBAR_code/SAC
python3 test_sac.py \
  --model_dir ./pytorch_models/fixed \
  --prefix SAC_velodyne_fixed_best \
  --episodes 100
```

For dynamic evaluation, use the dynamic checkpoint and add `--dynamic`:

```bash
python3 test_sac.py \
  --model_dir ./pytorch_models_dynamic/fixed \
  --prefix SAC_velodyne_dynamic_fixed_best \
  --dynamic \
  --episodes 100
```

Add `--random_goal` for random-goal evaluation and `--use_lstm_memory` when
the checkpoint was trained with cross-step LSTM memory.

## Scope And Licenses

The ROS package `catkin_ws/src/multi_robot_scenario/` retains the upstream MIT
license and copyright notice in its local `LICENSE` file. The files under
`catkin_ws/src/velodyne_simulator/` retain the upstream Velodyne BSD license
and copyright notices.

The SAC Python implementation under `SAC/` is original research code supplied
for review and reproduction. No open-source license is granted for that
directory; copying, modifying, or redistributing it requires the copyright
holder's permission. The Gazebo fire hydrant and cardboard box model files are
included because the supplied worlds reference them; keep their upstream model
metadata and verify any repository or journal redistribution requirements
before publication.
