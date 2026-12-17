#!/usr/bin/env python3

import math

import rospy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry


class DynamicObstacleController:
    def __init__(self):
        rospy.init_node("dynamic_obstacle_controller", anonymous=True)

        self.pub_obstacle_1 = rospy.Publisher("/cmd_vel_obstacle_1", Twist, queue_size=10)
        self.pub_obstacle_2 = rospy.Publisher("/cmd_vel_obstacle_2", Twist, queue_size=10)
        self.pub_obstacle_3 = rospy.Publisher("/cmd_vel_obstacle_3", Twist, queue_size=10)

        # Keep the original obstacle 1 trajectory: horizontal motion on x=[-1.5, 1.5].
        self.obs1_x_min = -1.5
        self.obs1_x_max = 1.5
        self.obs1_speed = 0.15
        self.obs1_direction = 1
        self.obs1_x = self.obs1_x_min

        # Keep the original obstacle 2 trajectory: vertical motion on y=[1.0, 2.5].
        self.obs2_y_min = 1.0
        self.obs2_y_max = 2.5
        self.obs2_speed = 0.10
        self.obs2_direction = 1
        self.obs2_y = self.obs2_y_min

        self.obs3_radius = 2.0
        self.obs3_speed = 0.12
        self.obs3_position = None
        self.obs3_odom_sub = rospy.Subscriber(
            "/odom_obstacle_3", Odometry, self.obstacle_3_odom_callback, queue_size=1
        )

        self.rate = rospy.Rate(20)
        self.dt = 1.0 / 20.0

    def update_obstacle_1(self):
        """Original obstacle 1: horizontal back-and-forth motion at 0.15 m/s."""
        twist = Twist()

        self.obs1_x += self.obs1_speed * self.obs1_direction * self.dt
        if self.obs1_x >= self.obs1_x_max:
            self.obs1_x = self.obs1_x_max
            self.obs1_direction = -1
        elif self.obs1_x <= self.obs1_x_min:
            self.obs1_x = self.obs1_x_min
            self.obs1_direction = 1

        twist.linear.x = self.obs1_speed * self.obs1_direction
        twist.linear.y = 0.0
        twist.angular.z = 0.0
        self.pub_obstacle_1.publish(twist if ENABLE_OBSTACLE_1 else Twist())

    def update_obstacle_2(self):
        """Original obstacle 2: vertical back-and-forth motion at 0.10 m/s."""
        twist = Twist()

        self.obs2_y += self.obs2_speed * self.obs2_direction * self.dt
        if self.obs2_y >= self.obs2_y_max:
            self.obs2_y = self.obs2_y_max
            self.obs2_direction = -1
        elif self.obs2_y <= self.obs2_y_min:
            self.obs2_y = self.obs2_y_min
            self.obs2_direction = 1

        twist.linear.x = 0.0
        twist.linear.y = self.obs2_speed * self.obs2_direction
        twist.angular.z = 0.0
        self.pub_obstacle_2.publish(twist if ENABLE_OBSTACLE_2 else Twist())

    def obstacle_3_odom_callback(self, msg):
        position = msg.pose.pose.position
        self.obs3_position = (position.x, position.y)

    def update_obstacle_3(self):
        if not ENABLE_OBSTACLE_3 or self.obs3_position is None:
            if not ENABLE_OBSTACLE_3:
                self.pub_obstacle_3.publish(Twist())
            return

        x, y = self.obs3_position
        radius = math.hypot(x, y)
        if radius < 1e-6:
            return

        radial_x = x / radius
        radial_y = y / radius
        radial_speed = max(
            -0.03, min(0.03, 0.5 * (self.obs3_radius - radius))
        )

        twist = Twist()
        twist.linear.x = -self.obs3_speed * radial_y + radial_speed * radial_x
        twist.linear.y = self.obs3_speed * radial_x + radial_speed * radial_y
        twist.angular.z = 0.0
        self.pub_obstacle_3.publish(twist)

    def run(self):
        rospy.loginfo("Dynamic obstacle controller started")
        rospy.loginfo("dynamic_obstacle_1: horizontal x=[-1.5, 1.5], speed=0.15 m/s")
        rospy.loginfo("dynamic_obstacle_2: vertical y=[1.0, 2.5], speed=0.10 m/s")
        rospy.loginfo("dynamic_obstacle_3: green cylinder, center=(0, 0), radius=2.0 m, speed=0.12 m/s")

        while not rospy.is_shutdown():
            self.update_obstacle_1()
            self.update_obstacle_2()
            self.update_obstacle_3()
            self.rate.sleep()


# Gazebo 定义：catkin_ws/src/multi_robot_scenario/launch/SAC_dynamic.world
# 完全移除障碍物1：分别用 <!-- --> 注释第2255-2264行和第2336-2398行的完整 model 块。
ENABLE_OBSTACLE_1 = True

# Gazebo 定义：catkin_ws/src/multi_robot_scenario/launch/SAC_dynamic.world
# 完全移除障碍物2：分别用 <!-- --> 注释第2265-2274行和第2399-2461行的完整 model 块。
ENABLE_OBSTACLE_2 = True

# Gazebo 定义：catkin_ws/src/multi_robot_scenario/launch/SAC_dynamic.world
# 完全移除障碍物3：分别用 <!-- --> 注释第2275-2284行和第2462-2524行的完整 model 块。
ENABLE_OBSTACLE_3 = True


if __name__ == "__main__":
    try:
        DynamicObstacleController().run()
    except rospy.ROSInterruptException:
        pass
