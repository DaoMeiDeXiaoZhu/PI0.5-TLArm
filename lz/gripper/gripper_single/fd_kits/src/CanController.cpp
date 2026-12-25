#include "fd_kits/can_controller/CanController.h"
#include <fstream>
#include <cstdlib>
#include <unistd.h>
#include <sys/ioctl.h>
#include <net/if.h>
#include <cstring>

CANController::CANController(const SudoMode& mode, const std::string& pwd, const std::string& ifname)
    : mode_(mode), password_(pwd), ifname_(ifname) {}

bool CANController::checkStatus() {
    // // 方法1：检查/sys文件系统
    // std::ifstream state_file("/sys/class/net/" + ifname_ + "/operstate");
    // if (state_file) {
    //     std::string state;
    //     state_file >> state;
    //     if (state == "up") return true;
    // }

    // 方法2：ioctl检查
    int sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock < 0) return false;
    
    struct ifreq ifr;
    strncpy(ifr.ifr_name, ifname_.c_str(), IFNAMSIZ);
    bool is_up = (ioctl(sock, SIOCGIFFLAGS, &ifr) >= 0) && 
                (ifr.ifr_flags & IFF_UP);
    close(sock);
    return is_up;
}

bool CANController::setUp(int bitrate) {
    return execCommand("ip link set " + ifname_ + " down") &&
           execCommand("ip link set " + ifname_ + " up type can bitrate " + 
                      std::to_string(bitrate));
}

bool CANController::execCommand(const std::string& cmd) {
    std::string full_cmd;
    
    switch(mode_) {
    case PASSWORDLESS:
        full_cmd = "sudo " + cmd;
        break;
    case PIPE_PASSWORD:
        full_cmd = "echo '" + password_ + "' | sudo -S " + cmd;
        break;
    case ENV_PASSWORD:
        setenv("SUDO_PASS", password_.c_str(), 1);
        full_cmd = "sudo -A " + cmd;
        unsetenv("SUDO_PASS");
        break;
    }
    
    return system(full_cmd.c_str()) == 0;
}