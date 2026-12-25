#include "fd_manipulator_cpp_pkg/gripper_inspire.h"

#include <cstdint> // for int32_t
#include <thread>    // For std::this_thread
#include <chrono>    // For duration and time units
#include <iostream>
#include <vector>

/**************************************** macro ******************************************/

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
/**************************************** others ******************************************/

GripperInspire::GripperInspire() {
}

GripperInspire::~GripperInspire() {}

bool GripperInspire::start()
{
    if( this->dev_.empty() || this->id_.empty() )
        return false;

    if( this->serial_.isOpen() )
        return true;

    serial_.setPort(this->dev_);
    serial_.setBaudrate(this->baud_rate_);
    serial::Timeout to =serial::Timeout::simpleTimeout(100);
    serial_.setTimeout(to);
    
    try
    {
        serial_.open();
    }
    catch(serial::IOException &e)
    {
        SYSTEM_STREAM_INFO_LOG << "serial unable to open" <<std::endl;
    }

    if(serial_.isOpen())
    {
        serial_.flushInput();
        SYSTEM_STREAM_INFO_LOG << "serial open success " << this->dev_ << " " << this->baud_rate_ << " " << this->id_ <<std::endl;
        return true;
    }

    serial_.close();
    return false;
}

bool GripperInspire::stop()
{
    if( this->isValid() ){
        serial_.close();
    }
        
    return false == serial_.isOpen();
}

bool GripperInspire::reStart()
{
    if( stop() ){
        return start();
    }
    return false;
}

bool GripperInspire::setDevComId(std::string id)
{
    if( this->isValid() ){
        // 传递数据到数组
        send_buffer_[0] = 0xEB;
        send_buffer_[1] = 0x90;
        send_buffer_[2] = static_cast<int32_t>(std::stoi(this->id_));
        send_buffer_[3] = 0x02;
        send_buffer_[4] = 0x04;
        send_buffer_[5] = static_cast<int32_t>(std::stoi(id));
        packAndSend();
        return checkResponse();
    }
    return false;
}

bool GripperInspire::setOpenLimit(int32_t max, int32_t min)
{
    if( this->isValid() ){
        // 传递数据到数组
        send_buffer_[0] = 0xEB;
        send_buffer_[1] = 0x90;
        send_buffer_[2] = static_cast<int32_t>(std::stoi(this->id_));
        send_buffer_[3] = 0x05;
        send_buffer_[4] = 0x12;
        unsigned int temp_int1,temp_int2;
        temp_int1 = (unsigned int)max;
        temp_int2 = (unsigned int)min;
        send_buffer_[5] = (temp_int1 & 0xFF);
        send_buffer_[6] = ((temp_int1 >> 8) & 0xFF);
        send_buffer_[7] = (temp_int2 & 0xFF);
        send_buffer_[8] = ((temp_int2 >> 8) & 0xFF);
        packAndSend();
        return checkResponse();
    }
    return false;
}

bool GripperInspire::setClearError()
{
    if( this->isValid() ){
        // 传递数据到数组
        send_buffer_[0] = 0xEB;
        send_buffer_[1] = 0x90;
        send_buffer_[2] = static_cast<int32_t>(std::stoi(this->id_));
        send_buffer_[3] = 0x01;
        send_buffer_[4] = 0x17;
        packAndSend();
        return checkResponse();
    }
    return false;
}

bool GripperInspire::setMovetGt(int32_t move)
{
    if( this->isValid() ){
        // 传递数据到数组
        send_buffer_[0] = 0xEB;
        send_buffer_[1] = 0x90;
        send_buffer_[2] = static_cast<int32_t>(std::stoi(this->id_));
        send_buffer_[3] = 0x03;
        send_buffer_[4] = 0x54;
        unsigned int temp_int1;
        temp_int1 = (unsigned int)move;
        send_buffer_[5] = (temp_int1 & 0xFF);
        send_buffer_[6] = ((temp_int1 >> 8) & 0xFF);
        packAndSend();
        return checkResponse();
    }
    return false;
}

bool GripperInspire::setMoveMax(int32_t speed)
{
    if( this->isValid() ){
        // 传递数据到数组
        send_buffer_[0] = 0xEB;
        send_buffer_[1] = 0x90;
        send_buffer_[2] = static_cast<int32_t>(std::stoi(this->id_));
        send_buffer_[3] = 0x03;
        send_buffer_[4] = 0x11;
        unsigned int temp_int1;
        temp_int1 = (unsigned int)speed;
        send_buffer_[5] = (temp_int1 & 0xFF);
        send_buffer_[6] = ((temp_int1 >> 8) & 0xFF);
        packAndSend();
        return checkResponse();
    }
    return false;
}

bool GripperInspire::setMoveMin(int32_t speed,int32_t power)
{
    if( this->isValid() ){
        // 传递数据到数组
        send_buffer_[0] = 0xEB;
        send_buffer_[1] = 0x90;
        send_buffer_[2] = static_cast<int32_t>(std::stoi(this->id_));
        send_buffer_[3] = 0x05;
        send_buffer_[4] = 0x10;
        unsigned int temp_int1,temp_int2;
        temp_int1 = (unsigned int)speed;
        temp_int2 = (unsigned int)power;
        send_buffer_[5] = (temp_int1 & 0xFF);
        send_buffer_[6] = ((temp_int1 >> 8) & 0xFF);
        send_buffer_[7] = (temp_int2 & 0xFF);
        send_buffer_[8] = ((temp_int2 >> 8) & 0xFF);
        packAndSend();
        return checkResponse();
    }
    return false;
}

bool GripperInspire::setMoveMinHold(int32_t speed, int32_t power)
{
    if( this->isValid() ){
        // 传递数据到数组
        send_buffer_[0] = 0xEB;
        send_buffer_[1] = 0x90;
        send_buffer_[2] = static_cast<int32_t>(std::stoi(this->id_));
        send_buffer_[3] = 0x05;
        send_buffer_[4] = 0x18;
        unsigned int temp_int1,temp_int2;
        temp_int1 = (unsigned int)speed;
        temp_int2 = (unsigned int)power;
        send_buffer_[5] = (temp_int1 & 0xFF);
        send_buffer_[6] = ((temp_int1 >> 8) & 0xFF);
        send_buffer_[7] = (temp_int2 & 0xFF);
        send_buffer_[8] = ((temp_int2 >> 8) & 0xFF);
        packAndSend();
        return checkResponse();
    }
    return false;
}

bool GripperInspire::setEStop()
{
    if( this->isValid() ){
        // 传递数据到数组
        send_buffer_[0] = 0xEB;
        send_buffer_[1] = 0x90;
        send_buffer_[2] = static_cast<int32_t>(std::stoi(this->id_));
        send_buffer_[3] = 0x01;
        send_buffer_[4] = 0x16;
        packAndSend();
        return checkResponse();
    }
    return false;
}

bool GripperInspire::setParam()
{
    if( this->isValid() ){
        // 传递数据到数组
        send_buffer_[0] = 0xEB;
        send_buffer_[1] = 0x90;
        send_buffer_[2] = static_cast<int32_t>(std::stoi(this->id_));
        send_buffer_[3] = 0x01;
        send_buffer_[4] = 0x01;
        packAndSend();
        return checkResponse();
    }
    return false;
}

bool GripperInspire::getOpenLimit()
{
    if( this->isValid() ){
        // 传递数据到数组
        send_buffer_[0] = 0xEB;
        send_buffer_[1] = 0x90;
        send_buffer_[2] = static_cast<int32_t>(std::stoi(this->id_));
        send_buffer_[3] = 0x01;
        send_buffer_[4] = 0x13;
        packAndSend();
        return checkResponse([this](std::vector<unsigned char> &recv_buffer){
            if (recv_buffer.size() < 9) {
                return false;
            }
            if(recv_buffer[4] == 0x13)
            {
                this->openmax_ = (recv_buffer[5] & 0xFF) + ((recv_buffer[6]<<8) & 0xFF00);
                this->openmin_ = (recv_buffer[7] & 0xFF) + ((recv_buffer[8]<<8) & 0xFF00);
                return true;
            }else{ 
                return false;
            } 
        });
    }
    return false;
}

bool GripperInspire::getCopen()
{
    if( this->isValid() ){
        // 传递数据到数组
        send_buffer_[0] = 0xEB;
        send_buffer_[1] = 0x90;
        send_buffer_[2] = static_cast<int32_t>(std::stoi(this->id_));
        send_buffer_[3] = 0x01;
        send_buffer_[4] = 0xD9;
        packAndSend();
        return checkResponse([this](std::vector<unsigned char> &recv_buffer){
            if (recv_buffer.size() < 7) {
                return false;
            }
            if(recv_buffer[4] == 0xD9)
            {
                int temp = recv_buffer[5] + ((recv_buffer[6]<<8) & 0xFF00);
                if(temp > 1000 && temp < 2000)
                {
                    temp = 1000;
                }
                if(temp > 30000)
                {
                   temp = 0;
                }
                this->copen_ = (float)(temp);
                return true;
            }
            else
            {
                return false;
            } 
        });
    }
    return false;
}

bool GripperInspire::getStatus()
{
    if( this->isValid() ){
        // 传递数据到数组
        send_buffer_[0] = 0xEB;
        send_buffer_[1] = 0x90;
        send_buffer_[2] = static_cast<int32_t>(std::stoi(this->id_));
        send_buffer_[3] = 0x01;
        send_buffer_[4] = 0x41;
        packAndSend();
        return checkResponse([this](std::vector<unsigned char> &recv_buffer){
            if (recv_buffer.size() < 8) {
                return false;
            }
            if(recv_buffer[4] == 0x41)
            {
                this->status_ = (recv_buffer[5]);
                this->error_ = (recv_buffer[6]);
                this->temp_ = (recv_buffer[7]);
                return true;
            }
            else
            {
                return false;
            } 
        });
    }
    return false;
}

void GripperInspire::packAndSend()
{
    int len = send_buffer_[3] + 5;
    checkSumming(len);
    serial_.write(send_buffer_, len);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
}

bool GripperInspire::checkResponse(std::function<bool(std::vector<unsigned char>&)> pfunc)
{
    // 原先只读一次 available()：应答若晚于发送后瞬间到达，或 USB 分片，会得到 0 字节或半包导致失败
    const int max_wait_ms = 200;
    const int step_ms = 2;
    int waited = 0;
    while (serial_.available() == 0 && waited < max_wait_ms) {
        std::this_thread::sleep_for(std::chrono::milliseconds(step_ms));
        waited += step_ms;
    }

    std::vector<unsigned char> recv_buffer;
    auto append_available = [&]() {
        int n = serial_.available();
        if (n <= 0) {
            return;
        }
        const size_t off = recv_buffer.size();
        recv_buffer.resize(off + static_cast<size_t>(n));
        serial_.read(&recv_buffer[off], n);
    };

    append_available();
    if (recv_buffer.empty()) {
        return false;
    }

    // 再短暂等待并补读，避免应答分两次进缓冲区
    std::this_thread::sleep_for(std::chrono::milliseconds(8));
    append_available();

    if (pfunc) {
        if (recv_buffer.size() < 5) {
            return false;
        }
        return pfunc(recv_buffer);
    }
    if (recv_buffer.size() <= 5) {
        return false;
    }
    return recv_buffer[5] == 0x01;
}
