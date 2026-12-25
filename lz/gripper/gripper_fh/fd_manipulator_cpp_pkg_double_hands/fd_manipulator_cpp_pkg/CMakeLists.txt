cmake_minimum_required(VERSION 3.8)
project(fd_manipulator_cpp_pkg)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# 查找依赖项
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(fd_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(message_filters REQUIRED)
find_package(serial REQUIRED)
find_package(example_interfaces REQUIRED)
find_package(std_msgs REQUIRED)  # 确保添加 std_msgs
find_package(rosidl_default_generators REQUIRED)#改
include_directories(include ${ament_INCLUDE_DIRS})

# 添加可执行文件
add_executable(fd_manipulator_node 
  src/fd_manipulator_node_app.cpp
  src/fd_manipulator_node.cpp
  src/gripper_inspire.cpp
)

# 添加依赖
ament_target_dependencies(fd_manipulator_node
  rclcpp
  fd_msgs
  serial
  std_msgs
)

# 安装目标
install(TARGETS
  fd_manipulator_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

# 测试和代码检查
if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

# 最后，调用 ament_package()
ament_package()

