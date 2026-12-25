#ifndef GRIPPER_INSPIRE_H
#define GRIPPER_INSPIRE_H

#include "serial/serial.h"
#include <string>
#include <functional>

class GripperInspire{
   public:
    GripperInspire();
    GripperInspire(const GripperInspire&)             = delete;
    GripperInspire(const GripperInspire&&)            = delete;
    GripperInspire& operator=(const GripperInspire&&) = delete;
    GripperInspire& operator=(const GripperInspire&)  = delete;
    ~GripperInspire();

    inline void setSerialPortParameters(std::string dev,uint64_t baud_rate){
        this->dev_ = dev;
        this->baud_rate_ = baud_rate;
    }
    inline void setDevId(std::string id){
        this->id_ = id;
    }
    inline bool isValid(){
        return this->serial_.isOpen();
    }
    bool start();
    bool stop();
    bool reStart();

    bool setDevComId(std::string id);
    bool setOpenLimit(int32_t max,int32_t min);
    bool setClearError();
    bool setMovetGt(int32_t move);
    bool setMoveMax(int32_t speed);
    bool setMoveMin(int32_t speed,int32_t power);
    bool setMoveMinHold(int32_t speed,int32_t power);
    bool setEStop();
    bool setParam();
    bool getOpenLimit();
    inline void getOpenLimitValue(double &openmax,double &openmin){
        openmax = this->openmax_;
        openmin = this->openmin_;
    }
    bool getCopen();
    inline double getCopenValue(){
        return copen_;
    }
    bool getStatus();
    inline void getStatusValue(int32_t &status,int32_t &error,int32_t &temp){
        status = this->status_;
        error = this->error_;
        temp = this->temp_;
    }

    private:
        inline void checkSumming(u_int8_t length){
            u_int8_t check_sum = 0;
            for(int i = 2;i < length - 1;i++)
            {
                check_sum += this->send_buffer_[i];
            }
            this->send_buffer_[length-1] = (check_sum & 0xFF);
        }
        void packAndSend();
        bool checkResponse(std::function<bool(std::vector<unsigned char>&)> = nullptr);

    private:
    std::string dev_;
    std::string id_;
    uint64_t baud_rate_ = 115200;
    serial::Serial serial_;
    unsigned char send_buffer_[64] = {0};
    unsigned char recv_buffer_[64] = {0};
    // cache
    double openmax_;
    double openmin_;
    double copen_;
    int32_t status_;
    int32_t error_;
    int32_t temp_;
};

#endif