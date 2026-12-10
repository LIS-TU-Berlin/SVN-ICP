#!/bin/bash
# Source ROS 2 Humble and the SVN-ICP workspace, then run the given command.
set -e
source /opt/ros/humble/setup.bash
source /ws/install/setup.bash
exec "$@"
