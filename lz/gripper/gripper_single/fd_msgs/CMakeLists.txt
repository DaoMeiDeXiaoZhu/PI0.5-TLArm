cmake_minimum_required(VERSION 3.8)
project(fd_msgs)

# 检查编译器兼容性
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# 查找依赖包
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(can_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)

# 递归查找指定目录下的所有.msg文件并返回相对路径列表
function(find_msg_files return_list root_dir file_suffix)
    # 初始化结果列表
    set(msg_files "")
    
    # 递归查找所有.msg文件
    file(GLOB_RECURSE found_files RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${root_dir}/*.${file_suffix})
    
    # 过滤出在指定目录及其子目录下的文件
    foreach(file ${found_files})
        # 确保文件路径以root_dir开头
        if(file MATCHES "^${root_dir}/.*")
            list(APPEND msg_files ${file})
        endif()
    endforeach()
    
    # 返回结果
    set(${return_list} ${msg_files} PARENT_SCOPE)
endfunction()
# 查找msg目录下的所有.msg .srv文件
find_msg_files(MSG_FILES "msg" "msg")
find_msg_files(SRV_FILES "srv" "srv")
find_msg_files(ACT_FILES "action" "action")

# 处理字符串列表
set(INTERFACE_FILES "")
foreach(ITEM_FILE ${MSG_FILES})
    list(APPEND INTERFACE_FILES "${ITEM_FILE}")
endforeach()
foreach(ITEM_FILE ${SRV_FILES})
    list(APPEND INTERFACE_FILES "${ITEM_FILE}")
endforeach()
foreach(ITEM_FILE ${ACT_FILES})
    list(APPEND INTERFACE_FILES "${ITEM_FILE}")
endforeach()

# 打印找到的 .msg 文件路径列表，用于调试
message(STATUS "\n\n\nDEBUG ---> Found .msg files: ${MSG_FILES}\n\n\n")
message(STATUS "\n\n\nDEBUG ---> Found .srv files: ${SRV_FILES}\n\n\n")
message(STATUS "\n\n\nDEBUG ---> Found .action files: ${ACT_FILES}\n\n\n")

# 设置消息文件
rosidl_generate_interfaces(${PROJECT_NAME}
  ${MSG_FILES}
  ${SRV_FILES}
  ${ACT_FILES}
  DEPENDENCIES
    sensor_msgs
    std_msgs
    geometry_msgs
    trajectory_msgs
    can_msgs 
)

# 设置包配置
if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

# 安装配置
install(
  DIRECTORY include/
  DESTINATION include
)

install(DIRECTORY msg
  DESTINATION share/${PROJECT_NAME}
)

install(DIRECTORY srv
  DESTINATION share/${PROJECT_NAME}
)

# 导出依赖
ament_export_dependencies(rosidl_default_runtime)
ament_export_dependencies(sensor_msgs)
ament_export_dependencies(std_msgs)
ament_export_dependencies(geometry_msgs)
ament_export_dependencies(trajectory_msgs)

# 导出包含目录
ament_export_include_directories(include)

# 生成包配置
ament_package()
