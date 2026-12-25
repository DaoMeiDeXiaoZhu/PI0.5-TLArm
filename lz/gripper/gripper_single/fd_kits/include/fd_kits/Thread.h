#pragma once
#ifndef FD_THREAD_H
#define FD_THREAD_H

#include <thread>

namespace fd
{
class Thread
{
public:
    Thread() : run_flag_(true)
    {

    }
    ~Thread()
    {
        ThreadStop();
    }
protected:
    /**
    * @brief  启动线程
    * @param[in] ms 线程循环时间
    * @return none
    */
    void ThreadStart(uint32_t ms = 10)
    {
        thread_ = std::thread([this, ms]
        {
            while (run_flag_)
            {
                ThreadRun();
                std::this_thread::sleep_for(std::chrono::milliseconds(ms));
            }
        });
    }
    /**
    * @brief  结束线程
    * @return none
    */
    void ThreadStop()
    {
        run_flag_ = false;
        if (thread_.joinable())
        {
            thread_.join();
        }
    }
    /**
    * @brief  线程运行接口
    * @param[in] none
    * @return none
    */
    virtual void ThreadRun() = 0;
private:
    std::thread                                thread_;
    bool                                       run_flag_;
};
}
#endif