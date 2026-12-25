# 力传感器数据消息

# 标准消息头
std_msgs/Header header

string[] sensor_name
# 传感器数据
float64[] forces

# 传感器状态标志 (0-正常, 1-警告, 2-错误)
uint8[] status

# 时间戳 (从传感器获取的原始时间戳)
builtin_interfaces/Time sensor_timestamp