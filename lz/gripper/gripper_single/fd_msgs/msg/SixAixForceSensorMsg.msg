# 六轴力传感器数据消息

# 标准消息头
std_msgs/Header header

# 左手传感器六轴数据 (Fx, Fy, Fz, Mx, My, Mz)
float64[6] left_forces

# 右手传感器六轴数据 (Fx, Fy, Fz, Mx, My, Mz)
float64[6] right_forces

# 传感器状态标志 (0-正常, 1-警告, 2-错误)
uint8 left_status
uint8 right_status

# 时间戳 (从传感器获取的原始时间戳)
builtin_interfaces/Time sensor_timestamp