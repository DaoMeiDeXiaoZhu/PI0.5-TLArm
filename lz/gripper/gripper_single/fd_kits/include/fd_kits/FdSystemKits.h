/*
 * FdSystemKits.h
 *  Created on: 2025年10月22日
 *  Author: huangsp
 */

#pragma once
#ifndef FD_SYSTEM_KITS_H
#define FD_SYSTEM_KITS_H

#include <string>
#include <cstdint>

namespace fd 
{

/**
 * @class FdSystemKit
 * @brief 系统信息工具类，提供获取进程信息和用户环境信息的功能
 * 
 * 该类封装了从系统环境获取进程名称和用户主目录的方法，
 * 适用于需要系统信息监控和管理的应用场景。
 */
class FdSystemKit 
{
public:
    /**
     * @brief 从/proc/self/cmdline获取当前进程名称
     * @return std::string 进程名称，如果获取失败返回"Unknown"
     * 
     * 该方法通过读取Linux系统的/proc文件系统来获取
     * 当前进程的命令行信息，并从中提取进程名称。
     */
    static std::string GetProcessName();

    /**
     * @brief 从环境变量获取用户主目录路径
     * @return std::string 用户主目录路径，如果获取失败返回"/home/user/"
     */
    static std::string GetUserHomePath();

    /**
     * @brief 从环境变量获取当前目录路径
     * @return std::string 当前目录路径，如果获取失败返回""
     */
    static std::string GetCwd();

    /**
     * 获取当前时间戳（毫秒）
     * @return 当前时间戳（毫秒）
     */
    static uint64_t GetCurrentTimestampMS();

    /**
     * 提取当前文件名
     * @return 文件名
     */
    static std::string ExtractFilename(const std::string& path);

    /**
     * @brief 获取当前时间的毫秒级格式化字符串
     * @return std::string 格式为 "YYYY-MM-DD HH:MM:SS.sss" 的时间字符串
     */
    static std::string GetCurrentTimeWithMilliseconds();

    /**
     * @brief 使用C风格字符串输出的版本
     * @param time_str 输出缓冲区
     * @param buffer_size 缓冲区大小
     * @return char* 格式化后的时间字符串
     */
    static char* FormatTimeWithMilliseconds(char* time_str, size_t buffer_size);

    /**
     * @brief 命令行执行器
     * @param 可执行文件名
     * @return 创建结果
     */
    static bool CommandLineExecutor(const std::string cmd);
};

}
#endif
