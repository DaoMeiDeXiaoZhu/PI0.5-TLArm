#ifndef FD_MANIPULATOR_NODE_H
#define FD_MANIPULATOR_NODE_H

#include "fd_manipulator_cpp_pkg/gripper_inspire.h"
#include "std_msgs/msg/float32.hpp"
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/u_int16.hpp"
#include "fd_msgs/srv/set_id.h"
#include "fd_msgs/srv/set_id.hpp"
#include "fd_msgs/srv/setopenlimit.h"
#include "fd_msgs/srv/setopenlimit.hpp"
#include "fd_msgs/srv/setclearerror.h"
#include "fd_msgs/srv/setclearerror.hpp"
#include "fd_msgs/srv/setmovetgt.h"
#include "fd_msgs/srv/setmovetgt.hpp"
#include "fd_msgs/srv/setmovemax.h"
#include "fd_msgs/srv/setmovemax.hpp"
#include "fd_msgs/srv/setmovemin.h"
#include "fd_msgs/srv/setmovemin.hpp"
#include "fd_msgs/srv/setmoveminhold.h"
#include "fd_msgs/srv/setmoveminhold.hpp"
#include "fd_msgs/srv/setestop.h"
#include "fd_msgs/srv/setestop.hpp"
#include "fd_msgs/srv/setparam.h"
#include "fd_msgs/srv/setparam.hpp"
#include "fd_msgs/srv/getopenlimit.h"
#include "fd_msgs/srv/getopenlimit.hpp"
#include "fd_msgs/srv/getcopen.h"
#include "fd_msgs/srv/getcopen.hpp"
#include "fd_msgs/srv/getstatus.h"
#include "fd_msgs/srv/getstatus.hpp"

class FDManipulatorNode : public rclcpp::Node {
   public:
    FDManipulatorNode();
    ~FDManipulatorNode();
    FDManipulatorNode(const FDManipulatorNode&)             = delete;
    FDManipulatorNode(const FDManipulatorNode&&)            = delete;
    FDManipulatorNode& operator=(const FDManipulatorNode&&) = delete;
    FDManipulatorNode& operator=(const FDManipulatorNode&)  = delete;

   private:
    GripperInspire driver;

    // 声明服务回调组
    rclcpp::CallbackGroup::SharedPtr callback_group_setID;
    rclcpp::CallbackGroup::SharedPtr callback_group_setopenlimit;
    rclcpp::CallbackGroup::SharedPtr callback_group_setclearerror;
    rclcpp::CallbackGroup::SharedPtr callback_group_setmovetgt;
    rclcpp::CallbackGroup::SharedPtr callback_group_setmovemax;
    rclcpp::CallbackGroup::SharedPtr callback_group_setmovemin;
    rclcpp::CallbackGroup::SharedPtr callback_group_setmoveminhold;
    rclcpp::CallbackGroup::SharedPtr callback_group_setestop;
    rclcpp::CallbackGroup::SharedPtr callback_group_setparam;
    rclcpp::CallbackGroup::SharedPtr callback_group_getopenlimit;
    rclcpp::CallbackGroup::SharedPtr callback_group_getcopen;
    rclcpp::CallbackGroup::SharedPtr callback_group_getstatus;

    // 声明服务端
    rclcpp::Service<fd_msgs::srv::SetID>::SharedPtr          SetID_Server;
    rclcpp::Service<fd_msgs::srv::Setopenlimit>::SharedPtr   Setopenlimit_Server;
    rclcpp::Service<fd_msgs::srv::Setclearerror>::SharedPtr  Setclearerror_Server;
    rclcpp::Service<fd_msgs::srv::Setmovetgt>::SharedPtr     Setmovetgt_Server;
    rclcpp::Service<fd_msgs::srv::Setmovemax>::SharedPtr     Setmovemax_Server;
    rclcpp::Service<fd_msgs::srv::Setmovemin>::SharedPtr     Setmovemin_Server;
    rclcpp::Service<fd_msgs::srv::Setmoveminhold>::SharedPtr Setmoveminhold_Server;
    rclcpp::Service<fd_msgs::srv::Setestop>::SharedPtr       Setestop_Server;
    rclcpp::Service<fd_msgs::srv::Setparam>::SharedPtr       Setparam_Server;
    rclcpp::Service<fd_msgs::srv::Getopenlimit>::SharedPtr   Getopenlimit_Server;
    rclcpp::Service<fd_msgs::srv::Getcopen>::SharedPtr       Getcopen_Server;
    rclcpp::Service<fd_msgs::srv::Getstatus>::SharedPtr      Getstatus_Server;

    // 声明回调函数，当收到要请求时调用该函数
    //设置夹爪ID
    void setIDCallback(const fd_msgs::srv::SetID::Request::SharedPtr  request,
                       const fd_msgs::srv::SetID::Response::SharedPtr response);
    //设置开口限位（最大开口度和最小开口度）
    void setOpenLimitCallback(const fd_msgs::srv::Setopenlimit::Request::SharedPtr  request,
                              const fd_msgs::srv::Setopenlimit::Response::SharedPtr response);
    //清除故障
    void setClearErrorCallback(const fd_msgs::srv::Setclearerror::Request::SharedPtr  request,
                               const fd_msgs::srv::Setclearerror::Response::SharedPtr response);
    //指定夹爪开口度
    void setMovetGtCallback(const fd_msgs::srv::Setmovetgt::Request::SharedPtr  request,
                            const fd_msgs::srv::Setmovetgt::Response::SharedPtr response);
    //以设置的速度松开
    void setMoveMaxCallback(const fd_msgs::srv::Setmovemax::Request::SharedPtr  request,
                            const fd_msgs::srv::Setmovemax::Response::SharedPtr response);
    //以设置的速度和力控阈值夹取
    void setMoveMinCallback(const fd_msgs::srv::Setmovemin::Request::SharedPtr  request,
                            const fd_msgs::srv::Setmovemin::Response::SharedPtr response);
    //以设置的速度和力控阈值持续夹取
    void setMoveMinHoldCallback(const fd_msgs::srv::Setmoveminhold::Request::SharedPtr  request,
                                const fd_msgs::srv::Setmoveminhold::Response::SharedPtr response);
    //急停
    void setEStopCallback(const fd_msgs::srv::Setestop::Request::SharedPtr  request,
                          const fd_msgs::srv::Setestop::Response::SharedPtr response);
    //参数固化
    void setParamCallback(const fd_msgs::srv::Setparam::Request::SharedPtr  request,
                          const fd_msgs::srv::Setparam::Response::SharedPtr response);
    //读取夹爪开口限位（最大开口度和最小开口度）
    void getOpenLimitCallback(const fd_msgs::srv::Getopenlimit::Request::SharedPtr  request,
                              const fd_msgs::srv::Getopenlimit::Response::SharedPtr response);
    //读取夹爪当前开口度
    void getCopenCallback(const fd_msgs::srv::Getcopen::Request::SharedPtr  request,
                          const fd_msgs::srv::Getcopen::Response::SharedPtr response);
    //读取夹爪运行状态
    void getStatusCallback(const fd_msgs::srv::Getstatus::Request::SharedPtr  request,
                           const fd_msgs::srv::Getstatus::Response::SharedPtr response);
   // 订阅器，用于接收话题 /fd_robot/manipulator/receive_movetgt
   rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr setMovetGt_left_sub_;
   rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr setMovetGt_right_sub_;

   // 订阅器，接收外部夹爪控制指令（UInt16）
   rclcpp::Subscription<std_msgs::msg::UInt16>::SharedPtr gripper_cmd_sub_;

   // 左右夹爪开口度发布器
   rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr opening_left_pub_;
   rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr opening_right_pub_;

   // 定时器
   rclcpp::TimerBase::SharedPtr timer_;

   // 独立发布线程
   std::thread publish_thread_left_;
   std::thread publish_thread_right_;
   std::thread poll_thread_left_;
   std::thread poll_thread_right_;
   std::atomic<bool> running_{true};
   std::atomic<bool> has_opening_left_{false};
   std::atomic<bool> has_opening_right_{false};
   std::atomic<float> latest_opening_left_{0.0F};
   std::atomic<float> latest_opening_right_{0.0F};
	   std::mutex driver_mutex_;
	   std::chrono::microseconds opening_publish_period_{8333};
	   std::chrono::microseconds opening_poll_period_{8333};
	   int last_gripper_cmd_left_{-1};
	   int last_gripper_cmd_right_{-1};
	   std::chrono::steady_clock::time_point last_gripper_cmd_left_time_{};
	   std::chrono::steady_clock::time_point last_gripper_cmd_right_time_{};
	   std::chrono::milliseconds duplicate_gripper_cmd_interval_{1000};

   // 独立轮询/发布循环
   void pollLoopLeft();
   void pollLoopRight();
   void publishLoopLeft();
   void publishLoopRight();

   // 左右夹爪订阅回调
   void subscriberSetMovetGtLeft(const std_msgs::msg::Float32::SharedPtr msg);
   void subscriberSetMovetGtRight(const std_msgs::msg::Float32::SharedPtr msg);

   // 外部夹爪控制指令回调（当收到1时，使用getCopenValue()设定开合度为700.0）
   void subscriberGripperCmdCallback(const std_msgs::msg::UInt16::SharedPtr msg);
   // 订阅器，用于接收话题 /fd_robot/manipulator/receive_movetgt
   
   rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr setMovetGt_sub_left;
   rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr setMovetGt_sub_right;
   // 订阅回调函数
   void subscriberSetMovetGt_left(const std_msgs::msg::Float32::SharedPtr msg);
   void subscriberSetMovetGt_right(const std_msgs::msg::Float32::SharedPtr msg);

   // 接收外部夹爪控制（0/1）：/fd_robot/fd_gripper_l
   // 1: 闭合并持续给力；0: 打开并停止持续给力
	   rclcpp::Subscription<std_msgs::msg::UInt16>::SharedPtr gripper_cmd_left_sub_;
	   bool shouldExecuteGripperCmdLeft(uint16_t cmd);
	   void subscriberGripperCmdLeft(const std_msgs::msg::UInt16::SharedPtr msg);
	   rclcpp::Subscription<std_msgs::msg::UInt16>::SharedPtr gripper_cmd_right_sub_;
	   bool shouldExecuteGripperCmdRight(uint16_t cmd);
	   void subscriberGripperCmdRight(const std_msgs::msg::UInt16::SharedPtr msg);   

   // 闭合/打开控制参数（用于 driver 的 speed/power）
   int32_t close_speed_{200};
   int32_t close_power_{200};
   int32_t open_speed_{200};

};

#endif
