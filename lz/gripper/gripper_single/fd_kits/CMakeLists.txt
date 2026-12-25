cmake_minimum_required(VERSION 3.8)
project(fd_kits)

# 编译器选项设置
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# 基础ROS2依赖包
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)

# 创建静态库
add_library(${PROJECT_NAME} src/FdSystemKits.cpp src/CanController.cpp)

# 静态库包含目录设置
target_include_directories(${PROJECT_NAME} PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# 静态库的ament依赖
ament_target_dependencies(${PROJECT_NAME}
    rclcpp
)

install(DIRECTORY include/
  DESTINATION include
)

# 安装配置
install(TARGETS ${PROJECT_NAME}
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

# 导出配置
ament_export_dependencies(rclcpp)
ament_export_include_directories(include)
ament_export_libraries(${PROJECT_NAME})

ament_package()
