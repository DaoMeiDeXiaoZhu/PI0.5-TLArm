#include "fd_manipulator_cpp_pkg/fd_manipulator_node.h"

using std::placeholders::_1;
using std::placeholders::_2;

/**************************************** macro ******************************************/

#define SERVICE_PREFIX (std::string("fd_robot/manipulator/"))

/**
 * @brief 日志输出等级 调试信息、正常运行信息、警告信息、错误信息、致命错误
 *
 */
#if 1
#ifndef SYSTEM_DEBUG_LOG
#define SYSTEM_DEBUG_LOG(...) \
    do {                      \
        printf("[DEBUG]: ");  \
        printf(__VA_ARGS__);  \
        printf("\n");         \
    } while (0)
#endif
#ifndef SYSTEM_INFO_LOG
#define SYSTEM_INFO_LOG(...) \
    do {                     \
        printf("[INFO]: ");  \
        printf(__VA_ARGS__); \
        printf("\n");        \
    } while (0)
#endif
#ifndef SYSTEM_WARN_LOG
#define SYSTEM_WARN_LOG(...) \
    do {                     \
        printf("[WARN]: ");  \
        printf(__VA_ARGS__); \
        printf("\n");        \
    } while (0)
#endif
#ifndef SYSTEM_ERROR_LOG
#define SYSTEM_ERROR_LOG(...) \
    do {                      \
        printf("[ERROR]: ");  \
        printf(__VA_ARGS__);  \
        printf("\n");         \
    } while (0)
#endif
#ifndef SYSTEM_FATAL_LOG
#define SYSTEM_FATAL_LOG(...) \
    do {                      \
        printf("[FATAL]: ");  \
        printf(__VA_ARGS__);  \
        printf("\n");         \
    } while (0)
#endif

#ifndef SYSTEM_STREAM_DEBUG_LOG
#define SYSTEM_STREAM_DEBUG_LOG std::cout << "[DEBUG]:"
#endif
#ifndef SYSTEM_STREAM_INFO_LOG
#define SYSTEM_STREAM_INFO_LOG std::cout << "[INFO]:"
#endif
#ifndef SYSTEM_STREAM_WARN_LOG
#define SYSTEM_STREAM_WARN_LOG std::cout << "[WARN]:"
#endif
#ifndef SYSTEM_STREAM_ERROR_LOG
#define SYSTEM_STREAM_ERROR_LOG std::cout << "[ERROR]:"
#endif
#ifndef SYSTEM_STREAM_FATAL_LOG
#define SYSTEM_STREAM_FATAL_LOG std::cout << "[FATAL]:"
#endif
#endif
/**************************************** macro ******************************************/
/**************************************** others *****************************************/

FDManipulatorNode::FDManipulatorNode() : Node("FDManipulatorNode") {
    std::string dev = "/dev/ttyUSB0";
    int baudrate = 115200;
    int id = 1;
    std::string prefix = "";
    bool publish_opening = true;
    double opening_publish_hz = 30.0;
    double opening_poll_hz = 30.0;
    this->declare_parameter<std::string>("dev", dev);
    this->declare_parameter<int>("baudrate", baudrate);
    this->declare_parameter<int>("id", id);
    this->declare_parameter<std::string>("prefix", prefix);
    this->declare_parameter<bool>("publish_opening", publish_opening);
    this->declare_parameter<double>("opening_publish_hz", opening_publish_hz);
    this->declare_parameter<double>("opening_poll_hz", opening_poll_hz);
    this->get_parameter("dev", dev);
    this->get_parameter("baudrate", baudrate);
    this->get_parameter("id", id);
    this->get_parameter("prefix", prefix);
    this->get_parameter("publish_opening", publish_opening);
    this->get_parameter("opening_publish_hz", opening_publish_hz);
    this->get_parameter("opening_poll_hz", opening_poll_hz);
    if (opening_publish_hz <= 0.0) {
        opening_publish_hz = 30.0;
    }
    if (opening_poll_hz <= 0.0) {
        opening_poll_hz = 30.0;
    }
    auto hz_to_period = [](double hz) {
        int period_us = static_cast<int>((1000000.0 / hz) + 0.5);
        if (period_us < 1) {
            period_us = 1;
        }
        return std::chrono::microseconds(period_us);
    };
    opening_publish_period_ = hz_to_period(opening_publish_hz);
    opening_poll_period_ = hz_to_period(opening_poll_hz);
    this->driver.setSerialPortParameters(dev, baudrate);
    std::string id_str = std::to_string(id);
    this->driver.setDevId(id_str);
    this->driver.start();

    RCLCPP_INFO(
        this->get_logger(),
        "FDManipulatorNode started: node=%s prefix=%s dev=%s baudrate=%d id=%s opening_publish_hz=%.2f publish_period_us=%ld opening_poll_hz=%.2f poll_period_us=%ld",
        this->get_name(), prefix.c_str(), dev.c_str(), baudrate, id_str.c_str(),
        opening_publish_hz, opening_publish_period_.count(), opening_poll_hz, opening_poll_period_.count());
    // 实例化回调组, 作用为避免死锁(请自行百度ROS2死锁)
    // callback_group_Hand_control = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    // callback_group_getangleact = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    // 实例化服务
    std::string service_prefix_id = SERVICE_PREFIX + prefix;
    SetID_Server                  = this->create_service<fd_msgs::srv::SetID>(service_prefix_id + "SetID",
                                                             std::bind(&FDManipulatorNode::setIDCallback, this, _1, _2),
                                                             rmw_qos_profile_services_default,
                                                             callback_group_setID);
    Setopenlimit_Server           = this->create_service<fd_msgs::srv::Setopenlimit>(service_prefix_id + "Setopenlimit",
                                                                           std::bind(&FDManipulatorNode::setOpenLimitCallback, this, _1, _2),
                                                                           rmw_qos_profile_services_default,
                                                                           callback_group_setopenlimit);
    Setclearerror_Server          = this->create_service<fd_msgs::srv::Setclearerror>(service_prefix_id + "Setclearerror",
                                                                             std::bind(&FDManipulatorNode::setClearErrorCallback, this, _1, _2),
                                                                             rmw_qos_profile_services_default,
                                                                             callback_group_setclearerror);
    Setmovetgt_Server             = this->create_service<fd_msgs::srv::Setmovetgt>(service_prefix_id + "Setmovetgt",
                                                                       std::bind(&FDManipulatorNode::setMovetGtCallback, this, _1, _2),
                                                                       rmw_qos_profile_services_default,
                                                                       callback_group_setmovetgt);
    Setmovemax_Server             = this->create_service<fd_msgs::srv::Setmovemax>(service_prefix_id + "Setmovemax",
                                                                       std::bind(&FDManipulatorNode::setMoveMaxCallback, this, _1, _2),
                                                                       rmw_qos_profile_services_default,
                                                                       callback_group_setmovemax);
    Setmovemin_Server             = this->create_service<fd_msgs::srv::Setmovemin>(service_prefix_id + "Setmovemin",
                                                                       std::bind(&FDManipulatorNode::setMoveMinCallback, this, _1, _2),
                                                                       rmw_qos_profile_services_default,
                                                                       callback_group_setmovemin);
    Setmoveminhold_Server         = this->create_service<fd_msgs::srv::Setmoveminhold>(service_prefix_id + "Setmoveminhold",
                                                                               std::bind(&FDManipulatorNode::setMoveMinHoldCallback, this, _1, _2),
                                                                               rmw_qos_profile_services_default,
                                                                               callback_group_setmoveminhold);
    Setestop_Server               = this->create_service<fd_msgs::srv::Setestop>(service_prefix_id + "Setestop",
                                                                   std::bind(&FDManipulatorNode::setEStopCallback, this, _1, _2),
                                                                   rmw_qos_profile_services_default,
                                                                   callback_group_setestop);
    Setparam_Server               = this->create_service<fd_msgs::srv::Setparam>(service_prefix_id + "Setparam",
                                                                   std::bind(&FDManipulatorNode::setParamCallback, this, _1, _2),
                                                                   rmw_qos_profile_services_default,
                                                                   callback_group_setparam);
    Getopenlimit_Server           = this->create_service<fd_msgs::srv::Getopenlimit>(service_prefix_id + "Getopenlimit",
                                                                           std::bind(&FDManipulatorNode::getOpenLimitCallback, this, _1, _2),
                                                                           rmw_qos_profile_services_default,
                                                                           callback_group_getopenlimit);
    Getcopen_Server               = this->create_service<fd_msgs::srv::Getcopen>(service_prefix_id + "Getcopen",
                                                                   std::bind(&FDManipulatorNode::getCopenCallback, this, _1, _2),
                                                                   rmw_qos_profile_services_default,
                                                                   callback_group_getcopen);
    Getstatus_Server              = this->create_service<fd_msgs::srv::Getstatus>(service_prefix_id + "Getstatus",
                                                                     std::bind(&FDManipulatorNode::getStatusCallback, this, _1, _2),
                                                                     rmw_qos_profile_services_default,
                                                                     callback_group_getstatus);
    std::string left_pub_topic = "/fd_robot/manipulator/" + prefix + "current_opening_left";
    opening_left_pub_ = this->create_publisher<std_msgs::msg::Float32>(left_pub_topic, 1);
    std::string right_pub_topic = "/fd_robot/manipulator/" + prefix + "current_opening_right";
    opening_right_pub_ = this->create_publisher<std_msgs::msg::Float32>(right_pub_topic, 1);

    if (publish_opening) {
        if (prefix == "left_") {
            poll_thread_left_ = std::thread(&FDManipulatorNode::pollLoopLeft, this);
            publish_thread_left_ = std::thread(&FDManipulatorNode::publishLoopLeft, this);
        } else if (prefix == "right_") {
            poll_thread_right_ = std::thread(&FDManipulatorNode::pollLoopRight, this);
            publish_thread_right_ = std::thread(&FDManipulatorNode::publishLoopRight, this);
        } else {
            RCLCPP_WARN(this->get_logger(), "prefix is not left_ or right_; publishing both opening topics");
            poll_thread_left_ = std::thread(&FDManipulatorNode::pollLoopLeft, this);
            poll_thread_right_ = std::thread(&FDManipulatorNode::pollLoopRight, this);
            publish_thread_left_ = std::thread(&FDManipulatorNode::publishLoopLeft, this);
            publish_thread_right_ = std::thread(&FDManipulatorNode::publishLoopRight, this);
        }
    } else {
        RCLCPP_WARN(this->get_logger(), "publish_opening=false; current opening polling disabled");
    }

    setMovetGt_sub_left = this->create_subscription<std_msgs::msg::Float32>(
            "/fd_robot/manipulator/receive_movetgt_left",
            1,
            std::bind(&FDManipulatorNode::subscriberSetMovetGt_left, this, _1)
        );

    setMovetGt_sub_right = this->create_subscription<std_msgs::msg::Float32>(
            "/fd_robot/manipulator/receive_movetgt_right",
            1,
            std::bind(&FDManipulatorNode::subscriberSetMovetGt_right, this, _1)
        );
    
    // 闭合/打开（0/1）控制：/fd_robot/fd_gripper_l
    // 1: 闭合并持续给力（使用 setMoveMinHold）
    // 0: 打开并停止持续给力（使用 setMoveMax）
    this->declare_parameter<int32_t>("close_speed", close_speed_);
    this->declare_parameter<int32_t>("close_power", close_power_);
    this->declare_parameter<int32_t>("open_speed", open_speed_);
    this->get_parameter("close_speed", close_speed_);
    this->get_parameter("close_power", close_power_);
    this->get_parameter("open_speed", open_speed_);

    gripper_cmd_left_sub_ = this->create_subscription<std_msgs::msg::UInt16>(
        "/fd_robot/fd_gripper_left",
        1,
        std::bind(&FDManipulatorNode::subscriberGripperCmdLeft, this, _1)
    );
    gripper_cmd_right_sub_ = this->create_subscription<std_msgs::msg::UInt16>(
        "/fd_robot/fd_gripper_right",
        1,
        std::bind(&FDManipulatorNode::subscriberGripperCmdRight, this, _1)
    );
}

FDManipulatorNode::~FDManipulatorNode() {
    running_ = false;
    if (poll_thread_left_.joinable()) {
        poll_thread_left_.join();
    }
    if (poll_thread_right_.joinable()) {
        poll_thread_right_.join();
    }
    if (publish_thread_left_.joinable()) {
        publish_thread_left_.join();
    }
    if (publish_thread_right_.joinable()) {
        publish_thread_right_.join();
    }
}

void FDManipulatorNode::setIDCallback(
    const fd_msgs::srv::SetID::Request::SharedPtr  request,
    const fd_msgs::srv::SetID::Response::SharedPtr response) {
    // 首先判断指令类型
    if (request->status == "set_id") {
        // request->gripper_id;
        // 打印指令类型
        SYSTEM_INFO_LOG("收到%s的请求", request->status.c_str());
        if (driver.setDevComId(std::to_string(request->gripper_setid))) {
            response->id_accepted = true;
            SYSTEM_INFO_LOG("设置指令成功");
        } else {
            response->id_accepted = false;
            SYSTEM_INFO_LOG("设置指令失败");
        }
    } else {
        //设置指令报错
        response->id_accepted = false;
        SYSTEM_INFO_LOG("收到一个错误请求:%s",
                        request->status.c_str());
    }
}

void FDManipulatorNode::setOpenLimitCallback(const fd_msgs::srv::Setopenlimit::Request::SharedPtr request, const fd_msgs::srv::Setopenlimit::Response::SharedPtr response) {
    // 首先判断指令类型
    if (request->status == "set_openlimit") {
        // 打印指令类型
        SYSTEM_INFO_LOG("收到%s的请求", request->status.c_str());
        if (driver.setOpenLimit(request->openmax, request->openmin)) {
            response->openlimit_accepted = true;
            SYSTEM_INFO_LOG("设置指令成功");
        } else {
            response->openlimit_accepted = false;
            SYSTEM_INFO_LOG("设置指令失败");
        }
    } else {
        //设置指令报错
        response->openlimit_accepted = false;
        SYSTEM_INFO_LOG("收到一个错误请求:%s", request->status.c_str());
    }
}

void FDManipulatorNode::setClearErrorCallback(const fd_msgs::srv::Setclearerror::Request::SharedPtr request, const fd_msgs::srv::Setclearerror::Response::SharedPtr response) {
    // 首先判断指令类型
    if (request->status == "set_clearerror") {
        // 打印指令类型
        SYSTEM_INFO_LOG("收到%s的请求", request->status.c_str());
        if (driver.setClearError()) {
            response->clearerror_accepted = true;
            SYSTEM_INFO_LOG("设置指令成功");
        } else {
            response->clearerror_accepted = false;
            SYSTEM_INFO_LOG("设置指令失败");
        }
    } else {
        //设置指令报错
        response->clearerror_accepted = false;
        SYSTEM_INFO_LOG("收到一个错误请求:%s", request->status.c_str());
    }
}

void FDManipulatorNode::setMovetGtCallback(const fd_msgs::srv::Setmovetgt::Request::SharedPtr request, const fd_msgs::srv::Setmovetgt::Response::SharedPtr response) {
    // 首先判断指令类型
    if (request->status == "set_move_tgt") {
        // 打印指令类型
        SYSTEM_INFO_LOG("收到%s的请求", request->status.c_str());
        if (driver.setMovetGt(request->movetgt)) {
            response->movetgt_accepted = true;
            SYSTEM_INFO_LOG("设置指令成功");
        } else {
            response->movetgt_accepted = false;
            SYSTEM_INFO_LOG("设置指令失败");
        }
    } else {
        //设置指令报错
        response->movetgt_accepted = false;
        SYSTEM_INFO_LOG("收到一个错误请求:%s", request->status.c_str());
    }
}

void FDManipulatorNode::setMoveMaxCallback(const fd_msgs::srv::Setmovemax::Request::SharedPtr request, const fd_msgs::srv::Setmovemax::Response::SharedPtr response) {
    // 首先判断指令类型
    if (request->status == "set_movemax") {
        // 打印指令类型
        SYSTEM_INFO_LOG("收到%s的请求", request->status.c_str());
        if (driver.setMoveMax(request->speed)) {
            response->movemax_accepted = true;
            SYSTEM_INFO_LOG("设置指令成功");
        } else {
            response->movemax_accepted = false;
            SYSTEM_INFO_LOG("设置指令失败");
        }
    } else {
        //设置指令报错
        response->movemax_accepted = false;
        SYSTEM_INFO_LOG("收到一个错误请求:%s", request->status.c_str());
    }
}

void FDManipulatorNode::setMoveMinCallback(const fd_msgs::srv::Setmovemin::Request::SharedPtr request, const fd_msgs::srv::Setmovemin::Response::SharedPtr response) {
    // 首先判断指令类型
    if (request->status == "set_movemin") {
        // 打印指令类型
        SYSTEM_INFO_LOG("收到%s的请求", request->status.c_str());
        if (driver.setMoveMin(request->speed, request->power)) {
            response->movemin_accepted = true;
            SYSTEM_INFO_LOG("设置指令成功");
        } else {
            response->movemin_accepted = false;
            SYSTEM_INFO_LOG("设置指令失败");
        }
    } else {
        //设置指令报错
        response->movemin_accepted = false;
        SYSTEM_INFO_LOG("收到一个错误请求:%s", request->status.c_str());
    }
}

void FDManipulatorNode::setMoveMinHoldCallback(const fd_msgs::srv::Setmoveminhold::Request::SharedPtr request, const fd_msgs::srv::Setmoveminhold::Response::SharedPtr response) {
    // 首先判断指令类型
    if (request->status == "set_moveminhold") {
        // 打印指令类型
        SYSTEM_INFO_LOG("收到%s的请求", request->status.c_str());
        if (driver.setMoveMinHold(request->speed, request->power)) {
            response->moveminhold_accepted = true;
            SYSTEM_INFO_LOG("设置指令成功");
        } else {
            response->moveminhold_accepted = false;
            SYSTEM_INFO_LOG("设置指令失败");
        }
    } else {
        //设置指令报错
        response->moveminhold_accepted = false;
        SYSTEM_INFO_LOG("收到一个错误请求:%s", request->status.c_str());
    }
}

void FDManipulatorNode::setEStopCallback(const fd_msgs::srv::Setestop::Request::SharedPtr request, const fd_msgs::srv::Setestop::Response::SharedPtr response) {
    // 首先判断指令类型
    if (request->status == "set_estop") {
        // 打印指令类型
        SYSTEM_INFO_LOG("收到%s的请求", request->status.c_str());
        if (driver.setEStop()) {
            response->estop_accepted = true;
            SYSTEM_INFO_LOG("设置指令成功");
        } else {
            response->estop_accepted = false;
            SYSTEM_INFO_LOG("设置指令失败");
        }
    } else {
        //设置指令报错
        response->estop_accepted = false;
        SYSTEM_INFO_LOG("收到一个错误请求:%s", request->status.c_str());
    }
}

void FDManipulatorNode::setParamCallback(const fd_msgs::srv::Setparam::Request::SharedPtr request, const fd_msgs::srv::Setparam::Response::SharedPtr response) {
    // 首先判断指令类型
    if (request->status == "set_param") {
        // 打印指令类型
        SYSTEM_INFO_LOG("收到%s的请求", request->status.c_str());
        if (driver.setParam()) {
            response->param_accepted = true;
            SYSTEM_INFO_LOG("设置指令成功");
        } else {
            response->param_accepted = false;
            SYSTEM_INFO_LOG("设置指令失败");
        }
    } else {
        //设置指令报错
        response->param_accepted = false;
        SYSTEM_INFO_LOG("收到一个错误请求:%s", request->status.c_str());
    }
}

void FDManipulatorNode::getOpenLimitCallback(const fd_msgs::srv::Getopenlimit::Request::SharedPtr request, const fd_msgs::srv::Getopenlimit::Response::SharedPtr response) {
    // 首先判断指令类型
    if (request->status == "get_openlimit") {
        // 打印请求
        SYSTEM_INFO_LOG("收到一个来自%s的指令", request->status.c_str());
        if (driver.getOpenLimit()) {
            double l_openmax, l_openmin;
            driver.getOpenLimitValue(l_openmax, l_openmin);
            response->openmax = (float)l_openmax;
            response->openmin = (float)l_openmin;
            SYSTEM_INFO_LOG("夹爪最大开口限度为:%f 最小开口限度为:%f",
                            response->openmax, response->openmin);
        } else {
            SYSTEM_INFO_LOG("无法读取夹爪开口限度");
        }
    } else {
        SYSTEM_INFO_LOG("收到一个非法请求,%s", request->status.c_str());
    }
}

void FDManipulatorNode::getCopenCallback(const fd_msgs::srv::Getcopen::Request::SharedPtr request, const fd_msgs::srv::Getcopen::Response::SharedPtr response) {
    // 首先判断指令类型
    if (request->status == "get_copen") {
        // 打印请求
        SYSTEM_INFO_LOG("收到一个来自%s的指令", request->status.c_str());
        if (driver.getCopen()) {
            response->copen = (float)driver.getCopenValue();
            SYSTEM_INFO_LOG("夹爪当前开口度为:%f",
                            response->copen);
        } else {
            SYSTEM_INFO_LOG("无法读取夹爪当前开口度");
        }
    } else {
        SYSTEM_INFO_LOG("收到一个非法请求,%s", request->status.c_str());
    }
}

void FDManipulatorNode::getStatusCallback(const fd_msgs::srv::Getstatus::Request::SharedPtr request, const fd_msgs::srv::Getstatus::Response::SharedPtr response) {
    // 首先判断指令类型
    if (request->status == "get_status") {
        // 打印请求
        SYSTEM_INFO_LOG("收到一个来自%s的指令", request->status.c_str());
        if (driver.getStatus()) {
            int32_t l_status;
            int32_t l_error;
            int32_t l_temp;
            driver.getStatusValue(l_status, l_error, l_temp);
            response->status = l_status;
            response->error  = l_error;
            response->temp   = l_temp;
            SYSTEM_INFO_LOG("夹爪当前状态码为:%d 故障码为:%d 温度为:%d",
                            response->status, response->error, response->temp);
        } else {
            SYSTEM_INFO_LOG("无法读取夹爪当前状态");
        }
    } else {
        SYSTEM_INFO_LOG("收到一个非法请求,%s", request->status.c_str());
    }
}

void FDManipulatorNode::pollLoopLeft()
{
    while (running_) {
        auto start = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(driver_mutex_);
            if (driver.getCopen()) {
                latest_opening_left_.store(static_cast<float>(driver.getCopenValue()));
                has_opening_left_.store(true);
            }
        }

        auto end = std::chrono::steady_clock::now();
        auto elapsed = end - start;
        auto sleep_time = opening_poll_period_ - std::chrono::duration_cast<std::chrono::microseconds>(elapsed);
        if (sleep_time.count() > 0) {
            std::this_thread::sleep_for(sleep_time);
        }
    }
}

void FDManipulatorNode::pollLoopRight()
{
    while (running_) {
        auto start = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(driver_mutex_);
            if (driver.getCopen()) {
                latest_opening_right_.store(static_cast<float>(driver.getCopenValue()));
                has_opening_right_.store(true);
            }
        }

        auto end = std::chrono::steady_clock::now();
        auto elapsed = end - start;
        auto sleep_time = opening_poll_period_ - std::chrono::duration_cast<std::chrono::microseconds>(elapsed);
        if (sleep_time.count() > 0) {
            std::this_thread::sleep_for(sleep_time);
        }
    }
}

void FDManipulatorNode::publishLoopLeft()
{
    while (running_) {
        auto start = std::chrono::steady_clock::now();

        if (has_opening_left_.load()) {
            auto msg = std_msgs::msg::Float32();
            msg.data = latest_opening_left_.load();
            opening_left_pub_->publish(msg);
        }

        auto end = std::chrono::steady_clock::now();
        auto elapsed = end - start;
        auto sleep_time = opening_publish_period_ - std::chrono::duration_cast<std::chrono::microseconds>(elapsed);
        if (sleep_time.count() > 0) {
            std::this_thread::sleep_for(sleep_time);
        }
    }
}

void FDManipulatorNode::publishLoopRight()
{
    while (running_) {
        auto start = std::chrono::steady_clock::now();

        if (has_opening_right_.load()) {
            auto msg = std_msgs::msg::Float32();
            msg.data = latest_opening_right_.load();
            opening_right_pub_->publish(msg);
        }

        auto end = std::chrono::steady_clock::now();
        auto elapsed = end - start;
        auto sleep_time = opening_publish_period_ - std::chrono::duration_cast<std::chrono::microseconds>(elapsed);
        if (sleep_time.count() > 0) {
            std::this_thread::sleep_for(sleep_time);
        }
    }
}

// void FDManipulatorNode::subscriberSetMovetGtLeft(const std_msgs::msg::Float32::SharedPtr msg)
// {
//     float target = msg->data;
//     RCLCPP_INFO(this->get_logger(), "收到左夹爪订阅的目标开度: %f", target);

//     // 调用驱动设置目标开度
//     std::lock_guard<std::mutex> lock(driver_mutex_);
//     if (driver.setMovetGt(target)) {
//         RCLCPP_INFO(this->get_logger(), "设置左夹爪目标开度成功");
//     } else {
//         RCLCPP_ERROR(this->get_logger(), "设置左夹爪目标开度失败");
//     }
// }


// void FDManipulatorNode::subscriberSetMovetGtRight(const std_msgs::msg::Float32::SharedPtr msg)
// {
//     float target = msg->data;
//     RCLCPP_INFO(this->get_logger(), "收到右夹爪订阅的目标开度: %f", target);

//     // 调用驱动设置目标开度
//     std::lock_guard<std::mutex> lock(driver_mutex_);
//     if (driver.setMovetGt(target)) {
//         RCLCPP_INFO(this->get_logger(), "设置右夹爪目标开度成功");
//     } else {
//         RCLCPP_ERROR(this->get_logger(), "设置右夹爪目标开度失败");
//     }
// }

// void FDManipulatorNode::subscriberGripperCmdCallback(const std_msgs::msg::UInt16::SharedPtr msg)
// {
//     uint16_t cmd = msg->data;
//     RCLCPP_INFO(this->get_logger(), "收到夹爪控制指令: %d", cmd);

//     std::lock_guard<std::mutex> lock(driver_mutex_);

//     if (cmd == 1) {
//         float opening_value = static_cast<float>(driver.getCopenValue());
//         RCLCPP_INFO(this->get_logger(), "夹爪当前开口度: %f, 设定开合度为: 700.0", opening_value);
//         if (driver.setMovetGt(620.0f)) {
//             RCLCPP_INFO(this->get_logger(), "设定开合度为700.0成功");
//         } else {
//             RCLCPP_ERROR(this->get_logger(), "设定开合度失败");
//         }
//     } else if (cmd == 0) {
//         RCLCPP_INFO(this->get_logger(), "设定夹爪开口度为: 1000.0");
//         if (driver.setMovetGt(1000.0f)) {
//             RCLCPP_INFO(this->get_logger(), "设定开合度为1000.0成功");
//         } else {
//             RCLCPP_ERROR(this->get_logger(), "设定开合度失败");
//         }
//     }
// }


void FDManipulatorNode::subscriberSetMovetGt_left(const std_msgs::msg::Float32::SharedPtr msg)
{
    float target = msg->data;
    RCLCPP_INFO(this->get_logger(), "收到订阅的目标开度: %f", target);
    std::lock_guard<std::mutex> lock(driver_mutex_);
    // 调用驱动设置目标开
    // 度
    std::string node_name = this->get_name();
         bool grasp_is_control = false;
    if (node_name.find("right") == std::string::npos) {
      grasp_is_control = true;
    }
    if (grasp_is_control) 
    {
        if( driver.setMovetGt(target))
        RCLCPP_INFO(this->get_logger(), "设置目标开度成功");
        else {
        RCLCPP_ERROR(this->get_logger(), "设置目标开度失败");
        }

    } 

}

void FDManipulatorNode::subscriberSetMovetGt_right(const std_msgs::msg::Float32::SharedPtr msg)
{
    float target = msg->data;
    RCLCPP_INFO(this->get_logger(), "收到right订阅的目标开度: %f", target);
    std::lock_guard<std::mutex> lock(driver_mutex_);
    // 调用驱动设置目标开度
    std::string node_name = this->get_name();
    //std::cout<<"node name =="<<node_name.c_str()<<std::endl;
    bool grasp_is_control = false;
    if (node_name.find("left") == std::string::npos) {
      grasp_is_control = true;   
    }
    if (grasp_is_control) 
    {
	if( driver.setMovetGt(target))
        RCLCPP_INFO(this->get_logger(), "设置目标开度成功");
	else {
        RCLCPP_ERROR(this->get_logger(), "设置目标开度失败");
    	}

    }
}


bool FDManipulatorNode::shouldExecuteGripperCmdLeft(uint16_t cmd)
{
    const auto now = std::chrono::steady_clock::now();
    if (last_gripper_cmd_left_ == static_cast<int>(cmd) &&
        now - last_gripper_cmd_left_time_ < duplicate_gripper_cmd_interval_) {
        return false;
    }
    last_gripper_cmd_left_ = static_cast<int>(cmd);
    last_gripper_cmd_left_time_ = now;
    return true;
}

bool FDManipulatorNode::shouldExecuteGripperCmdRight(uint16_t cmd)
{
    const auto now = std::chrono::steady_clock::now();
    if (last_gripper_cmd_right_ == static_cast<int>(cmd) &&
        now - last_gripper_cmd_right_time_ < duplicate_gripper_cmd_interval_) {
        return false;
    }
    last_gripper_cmd_right_ = static_cast<int>(cmd);
    last_gripper_cmd_right_time_ = now;
    return true;
}

void FDManipulatorNode::subscriberGripperCmdLeft(const std_msgs::msg::UInt16::SharedPtr msg)
{
    const uint16_t cmd = msg->data;
    std::string node_name = this->get_name();
    bool grasp_is_control = false;
    if (node_name.find("left") != std::string::npos) {
      grasp_is_control = true;   
    }
    if (grasp_is_control) 
    {
        if (!shouldExecuteGripperCmdLeft(cmd)) {
            return;
        }
        if (cmd == 1) {
            RCLCPP_INFO(this->get_logger(), "收到左夹爪命令: 闭合(1)，持续给力");
            std::lock_guard<std::mutex> lock(driver_mutex_);
            if (driver.setMoveMinHold(close_speed_, close_power_)) {
                SYSTEM_INFO_LOG("闭合(持续给力)成功");
            } else {
                SYSTEM_INFO_LOG("闭合(持续给力)失败");
            }
        } else if (cmd == 0) {
            RCLCPP_INFO(this->get_logger(), "收到左夹爪命令: 打开(0)，停止持续给力");
            std::lock_guard<std::mutex> lock(driver_mutex_);
            if (driver.setMoveMax(open_speed_)) {
                SYSTEM_INFO_LOG("打开(停止持续给力)成功");
            } else {
                SYSTEM_INFO_LOG("打开(停止持续给力)失败");
            }
        } else {
            RCLCPP_WARN(this->get_logger(), "收到左夹爪命令: 非法值 %u (期望 0/1)", cmd);
        }
    }
}

void FDManipulatorNode::subscriberGripperCmdRight(const std_msgs::msg::UInt16::SharedPtr msg)
{
    const uint16_t cmd = msg->data;
    std::string node_name = this->get_name();
    bool grasp_is_control = false;
    if (node_name.find("right") != std::string::npos) {
      grasp_is_control = true;   
    }
    if (grasp_is_control) 
    {
        if (!shouldExecuteGripperCmdRight(cmd)) {
            return;
        }
        if (cmd == 1) {
            RCLCPP_INFO(this->get_logger(), "收到右夹爪命令: 闭合(1)，持续给力");
            std::lock_guard<std::mutex> lock(driver_mutex_);
            if (driver.setMoveMinHold(close_speed_, close_power_)) {
                SYSTEM_INFO_LOG("闭合(持续给力)成功");
            } else {
                SYSTEM_INFO_LOG("闭合(持续给力)失败");
            }
        } else if (cmd == 0) {
            RCLCPP_INFO(this->get_logger(), "收到右夹爪命令: 打开(0)，停止持续给力");
            std::lock_guard<std::mutex> lock(driver_mutex_);
            if (driver.setMoveMax(open_speed_)) {
                SYSTEM_INFO_LOG("打开(停止持续给力)成功");
            } else {
                SYSTEM_INFO_LOG("打开(停止持续给力)失败");
            }
        } else {
            RCLCPP_WARN(this->get_logger(), "收到右夹爪命令: 非法值 %u (期望 0/1)", cmd);
        }
    }
}
