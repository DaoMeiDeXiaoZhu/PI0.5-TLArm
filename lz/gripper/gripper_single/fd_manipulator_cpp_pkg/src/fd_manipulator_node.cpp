#include "fd_manipulator_cpp_pkg/fd_manipulator_node.h"
#include <std_msgs/msg/float32.hpp>   // 包含 Float32 消息类型
#include <chrono>
#include <mutex>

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

FDManipulatorNode::FDManipulatorNode() : Node("FDManipulatorNode")
{
    std::string device = "/dev/ttyUSB0";
    int         baudrate = 115200;
    std::string id = "1";
    this->declare_parameter<std::string>("dev",device );
    this->declare_parameter<int>("baudrate", baudrate);
    this->declare_parameter<std::string>("id", id);
    this->get_parameter("dev", device);
    this->get_parameter("baudrate", baudrate);
    this->get_parameter("id", id);
    this->driver.setSerialPortParameters(device,baudrate);
    this->driver.setDevId(id);
    this->driver.start();

    RCLCPP_INFO(this->get_logger(), "实例化成功");
        // 实例化回调组, 作用为避免死锁(请自行百度ROS2死锁)
        //callback_group_Hand_control = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        //callback_group_getangleact = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        // 实例化服务
        SetID_Server = this->create_service<fd_msgs::srv::SetID>(SERVICE_PREFIX+"SetID",
                                    std::bind(&FDManipulatorNode::setIDCallback,this,_1,_2),
                                    rmw_qos_profile_services_default,
                                    callback_group_setID);
        Setopenlimit_Server = this->create_service<fd_msgs::srv::Setopenlimit>(SERVICE_PREFIX+"Setopenlimit",
                                    std::bind(&FDManipulatorNode::setOpenLimitCallback,this,_1,_2),
                                    rmw_qos_profile_services_default,
                                    callback_group_setopenlimit);
        Setclearerror_Server = this->create_service<fd_msgs::srv::Setclearerror>(SERVICE_PREFIX+"Setclearerror",
                                    std::bind(&FDManipulatorNode::setClearErrorCallback,this,_1,_2),
                                    rmw_qos_profile_services_default,
                                    callback_group_setclearerror);
        Setmovetgt_Server = this->create_service<fd_msgs::srv::Setmovetgt>(SERVICE_PREFIX+"Setmovetgt",
                                    std::bind(&FDManipulatorNode::setMovetGtCallback,this,_1,_2),
                                    rmw_qos_profile_services_default,
                                    callback_group_setmovetgt);
        Setmovemax_Server = this->create_service<fd_msgs::srv::Setmovemax>(SERVICE_PREFIX+"Setmovemax",
                                    std::bind(&FDManipulatorNode::setMoveMaxCallback,this,_1,_2),
                                    rmw_qos_profile_services_default,
                                    callback_group_setmovemax);
        Setmovemin_Server = this->create_service<fd_msgs::srv::Setmovemin>(SERVICE_PREFIX+"Setmovemin",
                                    std::bind(&FDManipulatorNode::setMoveMinCallback,this,_1,_2),
                                    rmw_qos_profile_services_default,
                                    callback_group_setmovemin);
        Setmoveminhold_Server = this->create_service<fd_msgs::srv::Setmoveminhold>(SERVICE_PREFIX+"Setmoveminhold",
                                    std::bind(&FDManipulatorNode::setMoveMinHoldCallback,this,_1,_2),
                                    rmw_qos_profile_services_default,
                                    callback_group_setmoveminhold);
        Setestop_Server = this->create_service<fd_msgs::srv::Setestop>(SERVICE_PREFIX+"Setestop",
                                    std::bind(&FDManipulatorNode::setEStopCallback,this,_1,_2),
                                    rmw_qos_profile_services_default,
                                    callback_group_setestop);
        Setparam_Server = this->create_service<fd_msgs::srv::Setparam>(SERVICE_PREFIX+"Setparam",
                                    std::bind(&FDManipulatorNode::setParamCallback,this,_1,_2),
                                    rmw_qos_profile_services_default,
                                    callback_group_setparam);
        Getopenlimit_Server = this->create_service<fd_msgs::srv::Getopenlimit>(SERVICE_PREFIX+"Getopenlimit",
                                    std::bind(&FDManipulatorNode::getOpenLimitCallback, this, _1, _2),
                                    rmw_qos_profile_services_default,
                                    callback_group_getopenlimit);
        Getcopen_Server = this->create_service<fd_msgs::srv::Getcopen>(SERVICE_PREFIX+"Getcopen",
                                    std::bind(&FDManipulatorNode::getCopenCallback, this, _1, _2),
                                    rmw_qos_profile_services_default,
                                    callback_group_getcopen);   
        Getstatus_Server = this->create_service<fd_msgs::srv::Getstatus>(SERVICE_PREFIX+"Getstatus",
                                    std::bind(&FDManipulatorNode::getStatusCallback, this, _1, _2),
                                    rmw_qos_profile_services_default,
                                    callback_group_getstatus);

        // 创建发布者，话题名 /fd_robot/manipulator/current_opening
        opening_pub_ = this->create_publisher<std_msgs::msg::Float32>("/fd_robot/manipulator/current_opening_single", 1);
        //opening_pub_ = this->create_publisher<std_msgs::msg::UInt16>("/fd_robot/manipulator/current_opening", 1);
        // 启动独立发布线程
        publish_thread_ = std::thread(&FDManipulatorNode::publishLoop, this);

        // 创建订阅器，话题名 /fd_robot/manipulator/receive_movetgt
        //setMovetGt_sub_ = this->create_subscription<std_msgs::msg::Float32>("/fd_robot/manipulator/receive_movetgt", 10);
        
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
            "/fd_robot/fd_gripper_single",
            rclcpp::QoS(1).reliable(), // 使用可靠传输
            std::bind(&FDManipulatorNode::subscriberGripperCmdLeft, this, _1)
        );

        setMovetGt_sub_ = this->create_subscription<std_msgs::msg::Float32>(
            "/fd_robot/manipulator/receive_movetgt_single",
            1,
            std::bind(&FDManipulatorNode::subscriberSetMovetGt, this, _1)
        );
        // 在构造函数最后添加
        std::this_thread::sleep_for(std::chrono::milliseconds(100)); // 等待订阅器注册
        // 创建定时器，周期30Hz
        // timer_ = this->create_wall_timer(
        //     std::chrono::milliseconds(10),
        //     std::bind(&FDManipulatorNode::publishCurrentOpening, this)
        // );
}

FDManipulatorNode::~FDManipulatorNode() {}

void FDManipulatorNode::setIDCallback(
    const fd_msgs::srv::SetID::Request::SharedPtr request,
    const fd_msgs::srv::SetID::Response::SharedPtr response) {
  // 首先判断指令类型
  if (request->status == "set_id") {
    // request->gripper_id;
    // 打印指令类型
    RCLCPP_INFO(this->get_logger(), "收到%s的请求", request->status.c_str());
    {
        std::lock_guard<std::mutex> lock(driver_mutex_);
        if( driver.setDevComId(std::to_string(request->gripper_setid)) ){
            response->id_accepted = true;
            SYSTEM_INFO_LOG("设置指令成功");
        }else{
            response->id_accepted = false;
            SYSTEM_INFO_LOG("设置指令失败");
        }
    }
  } else {
    //设置指令报错
    response->id_accepted = false;
    RCLCPP_INFO(this->get_logger(), "收到一个错误请求:%s",
                request->status.c_str());
  }
    }

    void FDManipulatorNode::setOpenLimitCallback(const fd_msgs::srv::Setopenlimit::Request::SharedPtr request, const fd_msgs::srv::Setopenlimit::Response::SharedPtr response)
    {
        // 首先判断指令类型
        if(request->status == "set_openlimit")
        {
            // 打印指令类型
            RCLCPP_INFO(this->get_logger(), "收到%s的请求", request->status.c_str());
            {
                std::lock_guard<std::mutex> lock(driver_mutex_);
                if( driver.setOpenLimit(request->openmax,request->openmin) ){
                    response->openlimit_accepted = true;
                    SYSTEM_INFO_LOG("设置指令成功");
                }else{
                    response->openlimit_accepted = false;
                    SYSTEM_INFO_LOG("设置指令失败");
                }
            }
        }
        else
        {
            //设置指令报错
            response->openlimit_accepted = false;
            RCLCPP_INFO(this->get_logger(), "收到一个错误请求:%s", request->status.c_str());
        }
    }

    void FDManipulatorNode::setClearErrorCallback(const fd_msgs::srv::Setclearerror::Request::SharedPtr request, const fd_msgs::srv::Setclearerror::Response::SharedPtr response)
    {
        // 首先判断指令类型
        if(request->status == "set_clearerror")
        {
            // 打印指令类型
            RCLCPP_INFO(this->get_logger(), "收到%s的请求", request->status.c_str());
            {
                std::lock_guard<std::mutex> lock(driver_mutex_);
                if( driver.setClearError() ){
                    response->clearerror_accepted = true;
                    SYSTEM_INFO_LOG("设置指令成功");
                }else{
                    response->clearerror_accepted = false;
                    SYSTEM_INFO_LOG("设置指令失败");
                }
            }
        }
        else
        {
            //设置指令报错
            response->clearerror_accepted = false;
            RCLCPP_INFO(this->get_logger(), "收到一个错误请求:%s", request->status.c_str());
        }
    }

    void FDManipulatorNode::setMovetGtCallback(const fd_msgs::srv::Setmovetgt::Request::SharedPtr request, const fd_msgs::srv::Setmovetgt::Response::SharedPtr response)
    {
        // 首先判断指令类型
        if(request->status == "set_move_tgt")
        {
            // 打印指令类型
            RCLCPP_INFO(this->get_logger(), "收到%s的请求", request->status.c_str());
            {
                std::lock_guard<std::mutex> lock(driver_mutex_);
                if( driver.setMovetGt(request->movetgt) ){
                    response->movetgt_accepted = true;
                    SYSTEM_INFO_LOG("设置指令成功");
                }else{
                    response->movetgt_accepted = false;
                    SYSTEM_INFO_LOG("设置指令失败");
                }
            }
        }
        else
        {
            //设置指令报错
            response->movetgt_accepted = false;
            RCLCPP_INFO(this->get_logger(), "收到一个错误请求:%s", request->status.c_str());
        }
    }

    void FDManipulatorNode::setMoveMaxCallback(const fd_msgs::srv::Setmovemax::Request::SharedPtr request, const fd_msgs::srv::Setmovemax::Response::SharedPtr response)
    {
        // 首先判断指令类型
        if(request->status == "set_movemax")
        {
            // 打印指令类型
            RCLCPP_INFO(this->get_logger(), "收到%s的请求", request->status.c_str());
            {
                std::lock_guard<std::mutex> lock(driver_mutex_);
                if( driver.setMoveMax(request->speed) ){
                    response->movemax_accepted = true;
                    SYSTEM_INFO_LOG("设置指令成功");
                }else{
                    response->movemax_accepted = false;
                    SYSTEM_INFO_LOG("设置指令失败");
                }
            }
        }
        else
        {
            //设置指令报错
            response->movemax_accepted = false;
            RCLCPP_INFO(this->get_logger(), "收到一个错误请求:%s", request->status.c_str());
        }
    }

    void FDManipulatorNode::setMoveMinCallback(const fd_msgs::srv::Setmovemin::Request::SharedPtr request, const fd_msgs::srv::Setmovemin::Response::SharedPtr response)
    {
        // 首先判断指令类型
        if(request->status == "set_movemin")
        {
            // 打印指令类型
            RCLCPP_INFO(this->get_logger(), "收到%s的请求", request->status.c_str());
            {
                std::lock_guard<std::mutex> lock(driver_mutex_);
                if( driver.setMoveMin(request->speed,request->power) ){
                    response->movemin_accepted = true;
                    SYSTEM_INFO_LOG("设置指令成功");
                }else{
                    response->movemin_accepted = false;
                    SYSTEM_INFO_LOG("设置指令失败");
                }
            }
        }
        else
        {
            //设置指令报错
            response->movemin_accepted = false;
            RCLCPP_INFO(this->get_logger(), "收到一个错误请求:%s", request->status.c_str());
        }
    }

    void FDManipulatorNode::setMoveMinHoldCallback(const fd_msgs::srv::Setmoveminhold::Request::SharedPtr request, const fd_msgs::srv::Setmoveminhold::Response::SharedPtr response)
    {
        // 首先判断指令类型
        if(request->status == "set_moveminhold")
        {
            // 打印指令类型
            RCLCPP_INFO(this->get_logger(), "收到%s的请求", request->status.c_str());
            {
                std::lock_guard<std::mutex> lock(driver_mutex_);
                if( driver.setMoveMinHold(request->speed,request->power) ){
                    response->moveminhold_accepted = true;
                    SYSTEM_INFO_LOG("设置指令成功");
                }else{
                    response->moveminhold_accepted = false;
                    SYSTEM_INFO_LOG("设置指令失败");
                }
            }
        }
        else
        {
            //设置指令报错
            response->moveminhold_accepted = false;
            RCLCPP_INFO(this->get_logger(), "收到一个错误请求:%s", request->status.c_str());
        }
    }

    void FDManipulatorNode::setEStopCallback(const fd_msgs::srv::Setestop::Request::SharedPtr request, const fd_msgs::srv::Setestop::Response::SharedPtr response)
    {
        // 首先判断指令类型
        if(request->status == "set_estop")
        {
            // 打印指令类型
            RCLCPP_INFO(this->get_logger(), "收到%s的请求", request->status.c_str());
            {
                std::lock_guard<std::mutex> lock(driver_mutex_);
                if( driver.setEStop() ){
                    response->estop_accepted = true;
                    SYSTEM_INFO_LOG("设置指令成功");
                }else{
                    response->estop_accepted = false;
                    SYSTEM_INFO_LOG("设置指令失败");
                }
            }
        }
        else
        {
            //设置指令报错
            response->estop_accepted = false;
            RCLCPP_INFO(this->get_logger(), "收到一个错误请求:%s", request->status.c_str());
        }
    }

    void FDManipulatorNode::setParamCallback(const fd_msgs::srv::Setparam::Request::SharedPtr request, const fd_msgs::srv::Setparam::Response::SharedPtr response)
    {
        // 首先判断指令类型
        if(request->status == "set_param")
        {
            // 打印指令类型
            RCLCPP_INFO(this->get_logger(), "收到%s的请求", request->status.c_str());
            {
                std::lock_guard<std::mutex> lock(driver_mutex_);
                if( driver.setParam() ){
                    response->param_accepted = true;
                    SYSTEM_INFO_LOG("设置指令成功");
                }else{
                    response->param_accepted = false;
                    SYSTEM_INFO_LOG("设置指令失败");
                }
            }
        }
        else
        {
            //设置指令报错
            response->param_accepted = false;
            RCLCPP_INFO(this->get_logger(), "收到一个错误请求:%s", request->status.c_str());
        }
    }

    void FDManipulatorNode::getOpenLimitCallback(const fd_msgs::srv::Getopenlimit::Request::SharedPtr request, const fd_msgs::srv::Getopenlimit::Response::SharedPtr response)
    {
        // 首先判断指令类型
        if(request->status == "get_openlimit")
        {
            // 打印请求
            RCLCPP_INFO(this->get_logger(), "收到一个来自%s的指令", request->status.c_str());
            {
                std::lock_guard<std::mutex> lock(driver_mutex_);
                if( driver.getOpenLimit() ){
                    double l_openmax, l_openmin;
                    driver.getOpenLimitValue(l_openmax, l_openmin);
                    response->openmax = (float)l_openmax;
                    response->openmin = (float)l_openmin;
                    RCLCPP_INFO(this->get_logger(), "夹爪最大开口限度为:%f 最小开口限度为:%f", 
                    response->openmax,response->openmin);
                }else{
                    SYSTEM_INFO_LOG("无法读取夹爪开口限度");
                }
            }
        }
        else
        {
            RCLCPP_INFO(this->get_logger(), "收到一个非法请求,%s", request->status.c_str());
        }
    }

    void FDManipulatorNode::getCopenCallback(const fd_msgs::srv::Getcopen::Request::SharedPtr request, const fd_msgs::srv::Getcopen::Response::SharedPtr response)
    {
        // 首先判断指令类型
        if(request->status == "get_copen")
        {
            // 打印请求
            RCLCPP_INFO(this->get_logger(), "收到一个来自%s的指令", request->status.c_str());
            {
                std::lock_guard<std::mutex> lock(driver_mutex_);
                if( driver.getCopen() ){
                    response->copen = (float)driver.getCopenValue();
                    RCLCPP_INFO(this->get_logger(), "夹爪当前开口度为:%f", 
                    response->copen);
                }else{
                    SYSTEM_INFO_LOG("无法读取夹爪当前开口度");
                }
            }
        }
        else
        {
            RCLCPP_INFO(this->get_logger(), "收到一个非法请求,%s", request->status.c_str());
        }
    }

    void FDManipulatorNode::getStatusCallback(const fd_msgs::srv::Getstatus::Request::SharedPtr request, const fd_msgs::srv::Getstatus::Response::SharedPtr response)
   {
        
        
        // 首先判断指令类型
        if(request->status == "get_status")
        {
            // 打印请求
            RCLCPP_INFO(this->get_logger(), "收到一个来自%s的指令", request->status.c_str());
            {
                std::lock_guard<std::mutex> lock(driver_mutex_);
                if( driver.getStatus() ){
                    int32_t l_status;
                    int32_t l_error;
                    int32_t l_temp;
                    driver.getStatusValue(l_status,l_error,l_temp);
                    response->status = l_status;
                    response->error = l_error;
                    response->temp = l_temp;
                    RCLCPP_INFO(this->get_logger(), "夹爪当前状态码为:%d 故障码为:%d 温度为:%d", 
                    response->status,response->error,response->temp);
                }else{
                    SYSTEM_INFO_LOG("无法读取夹爪当前状态");
                }
            }
        }
        else
        {
            RCLCPP_INFO(this->get_logger(), "收到一个非法请求,%s", request->status.c_str());
        }
    }



// // 发布夹爪状态二值化：0/1 (UInt16)
// void FDManipulatorNode::publishLoop()
// {
//     while (running_) {
//         auto start = std::chrono::steady_clock::now();

//         // 执行左夹爪发布
//         {
//             std::lock_guard<std::mutex> lock(driver_mutex_);
//             if (driver.getCopen()) {
//                 auto msg = std_msgs::msg::UInt16();
//                 // 将夹爪开口度二值化输出：
//                 // 開口度 > 900.0 -> 发布 0
//                 // 開口度 < 900.0 -> 发布 1
//                 const float copen = static_cast<float>(driver.getCopenValue());
//                 msg.data = (copen > 900.0f) ? 0 : 1;
//                 opening_pub_->publish(msg);
//             }
//         }

//         // 计算耗时，并休眠剩余时间以实现固定周期
//         auto end = std::chrono::steady_clock::now();
//         auto elapsed = end - start;
//         auto sleep_time = period_ - std::chrono::duration_cast<std::chrono::milliseconds>(elapsed);
//         //printf("sleep_time: %d\n", sleep_time.count());
//         if (sleep_time.count() > 0) {
//             std::this_thread::sleep_for(sleep_time);
//         } else {
//             // 超时仍继续循环，但不再打印 warn，避免刷屏
//             //RCLCPP_WARN(this->get_logger(), "publishLoop 执行超时");
//         }
//     }
// }


// 发布夹爪状态数值0.0-1000.0 float32格式
void FDManipulatorNode::publishLoop()
{
    while (running_) {
        auto start = std::chrono::steady_clock::now();

        // 执行左夹爪发布
        {
            std::lock_guard<std::mutex> lock(driver_mutex_);
            if (driver.getCopen()) {
                auto msg = std_msgs::msg::Float32();
                msg.data = static_cast<float>(driver.getCopenValue());
                opening_pub_->publish(msg);
            }
        }

        // 计算耗时，并休眠剩余时间以实现固定周期
        auto end = std::chrono::steady_clock::now();
        auto elapsed = end - start;
        auto sleep_time = period_ - std::chrono::duration_cast<std::chrono::milliseconds>(elapsed);
        //printf("sleep_time: %d\n", sleep_time.count());
        if (sleep_time.count() > 0) {
            std::this_thread::sleep_for(sleep_time);
        } else {
            // 超时仍继续循环，但不再打印 warn，避免刷屏
            //RCLCPP_WARN(this->get_logger(), "publishLoop 执行超时");
        }
    }
}

void FDManipulatorNode::subscriberSetMovetGt(const std_msgs::msg::Float32::SharedPtr msg)
{
    float target = msg->data;
    RCLCPP_INFO(this->get_logger(), "收到订阅的目标开度: %f", target);
    
    std::lock_guard<std::mutex> lock(driver_mutex_);
    if (driver.setMovetGt(static_cast<int32_t>(target))) {
        RCLCPP_INFO(this->get_logger(), "设置目标开度成功");
    } else {
        RCLCPP_ERROR(this->get_logger(), "设置目标开度失败");
    }
}

void FDManipulatorNode::subscriberGripperCmdLeft(const std_msgs::msg::UInt16::SharedPtr msg)
{
    const uint16_t cmd = msg->data;

    if (cmd == 1) {
        RCLCPP_INFO(this->get_logger(), "收到左夹爪命令: 闭合(1)，持续给力");
        std::lock_guard<std::mutex> lock(driver_mutex_);
        //const int32_t pick_power = 800;  // 夹取力度（power）固定为 300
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

