#pragma once
#include <string>
#include <functional>

class CANController {
public:
    enum SudoMode {
        PASSWORDLESS,  // 方法1：配置sudoers免密码
        PIPE_PASSWORD, // 方法2：通过管道传密码
        ENV_PASSWORD   // 方法3：环境变量传密码
    };

    explicit CANController(const SudoMode& mode = PIPE_PASSWORD, 
                         const std::string& pwd = "",
                         const std::string& ifname = "can0");
    bool checkStatus();
    bool setUp(int bitrate = 1000000);
    
private:
    bool execCommand(const std::string& cmd);
    SudoMode mode_;
    std::string password_;
    std::string ifname_;
};