#include "fd_kits/FdSystemKits.h"
#include "rclcpp/rclcpp.hpp"
#include <string>
#include <fstream>
#include <mutex>
#include <chrono>
#include <memory>
#include <ctime>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <sys/stat.h>
#include <unistd.h>
#include <cstring>

#define PATH_MAX    (1024)

namespace fd 
{
    std::string FdSystemKit::GetProcessName() 
    {
        std::ifstream cmdline_file("/proc/self/cmdline");
        if (cmdline_file.is_open()) {
            std::stringstream buffer;
            buffer << cmdline_file.rdbuf();
            std::string cmdline = buffer.str();
            cmdline_file.close();
            
            // cmdline以null字符分隔，我们取第一个部分
            size_t null_pos = cmdline.find('\0');
            if (null_pos != std::string::npos) {
                cmdline = cmdline.substr(0, null_pos);
        }
        
        // 提取文件名部分
        size_t last_slash = cmdline.find_last_of('/');
        if (last_slash != std::string::npos) {
                    return cmdline.substr(last_slash + 1);
            }
            return cmdline;
        }
        return "Unknown";
    }

    std::string FdSystemKit::GetUserHomePath() 
    {
        const char* home_env = getenv("HOME");
        if (home_env) {
            return std::string(home_env);
        }
        return "/home/user/";
    }

    std::string FdSystemKit::GetCwd() 
    {
        char buffer[PATH_MAX];
        if (getcwd(buffer, sizeof(buffer)) != nullptr) 
        {
            return std::string(buffer);
        }
        return "";
    }

    /**
     * 获取当前时间戳（毫秒）
     * @return 当前时间戳（毫秒）
     */
    uint64_t FdSystemKit::GetCurrentTimestampMS() 
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()
        ).count();
    }

    std::string FdSystemKit::ExtractFilename(const std::string& path) 
    {
        size_t pos = path.find_last_of('/');
        if (pos != std::string::npos) {
            return path.substr(pos + 1);
        }
        return path; // 如果没有分隔符，返回原字符串
    }

    /**
     * @brief 获取当前时间的毫秒级格式化字符串
     * @return std::string 格式为 "YYYY-MM-DD HH:MM:SS.sss" 的时间字符串
     */
    std::string FdSystemKit::GetCurrentTimeWithMilliseconds() 
    {
        // 获取当前时间点
        auto now = std::chrono::system_clock::now();
        
        // 转换为time_t（秒级精度）
        auto now_time_t = std::chrono::system_clock::to_time_t(now);
        
        // 获取毫秒部分
        auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(
            now.time_since_epoch()) % 1000;
        
        // 格式化为字符串
        std::tm* time_info = std::localtime(&now_time_t);
        
        char time_buffer[80];
        std::strftime(time_buffer, sizeof(time_buffer), 
                    "%Y-%m-%d %H:%M:%S", time_info);
        
        // 组合秒级时间和毫秒部分
        std::stringstream ss;
        ss << time_buffer << "." << std::setfill('0') << std::setw(3) << milliseconds.count();
        
        return ss.str();
    }

    /**
     * @brief 使用C风格字符串输出的版本
     * @param time_str 输出缓冲区
     * @param buffer_size 缓冲区大小
     * @return char* 格式化后的时间字符串
     */
    char* FdSystemKit::FormatTimeWithMilliseconds(char* time_str, size_t buffer_size) 
    {
        auto now = std::chrono::system_clock::now();
        auto now_time_t = std::chrono::system_clock::to_time_t(now);
        auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(
            now.time_since_epoch()) % 1000;
        
        std::tm* time_info = std::localtime(&now_time_t);
        
        // 先格式化秒级部分
        std::strftime(time_str, buffer_size, "%Y-%m-%d %H:%M:%S", time_info);
        
        // 在秒级时间后添加毫秒部分，使用 %ld 匹配 long int 类型
        char final_buffer[100];
        std::snprintf(final_buffer, sizeof(final_buffer), 
                    "%s.%03ld", time_str, milliseconds.count());
        
        // 复制回原缓冲区
        std::strncpy(time_str, final_buffer, buffer_size - 1);
        time_str[buffer_size - 1] = '\0';
        
        return time_str;
    }

    /**
     * @brief 命令行执行器
     * @param 可执行文件名
     * @return 创建结果
     */
    bool FdSystemKit::CommandLineExecutor(const std::string cmd){
    #ifdef _WIN32
    #else
        // --- Linux/Unix Implementation ---
        pid_t pid = fork();
        if (pid == -1) {
            return false;
        } else if (pid > 0) {
            return true;
        } else {
            int ret = system(cmd.c_str());
            // system 执行完毕后，进程退出
            _exit(WEXITSTATUS(ret)); 
        }
    #endif
    }
}