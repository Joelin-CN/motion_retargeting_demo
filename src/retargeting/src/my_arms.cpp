#include "my_arms.hpp"
#include "matrix_calcu.hpp"

#include <cmath>

const double PI = acos(-1.0);

Joint::Joint(int id , 
             double link_length, double link_twist, double link_offset, double joint_angle, Joint_type j_t){
    this->_id = id;
    this->_link_length = link_length;
    this->_link_twist = link_twist * PI/ 180.0;
    this->_link_offset = link_offset;
    this->_joint_angle = joint_angle * PI/ 180.0;
    this->_joint_type = j_t;            

};

bool Joint::initialize(){
    if(this->_is_initialized == false){
        this->_joint_initialize();
        std::cout << "[Joint] initialize : Initialized Successfully! \n"<< std::endl;
        return true;
    }
    else{
        std::cout << "[Joint] initialize : Already Initialized! \n"<< std::endl;
        return false;
    }


};



void Joint::update_all_joints_status(std::array<double,128> new_joints_status){
    // 更新所有的关节参数,并更新旋转矩阵和变换矩阵
    for(int i = 0; i < 128; i++){
        this->_update_current_joint_parameters(new_joints_status[i]);
        this->_calculate_rotation_matrix();
        this->_calculate_transformation_matrix();
    };



};


void Joint::update_single_joint_status(double new_joint_status){
    // 更新单个关节参数,并更新旋转矩阵和变换矩阵
    this->_update_current_joint_parameters(new_joint_status);
    this->_calculate_rotation_matrix();
    this->_calculate_transformation_matrix();
};


void Joint::update_link_length(double new_link_length){
    this->_link_length = new_link_length;
};


void Joint::update_link_twist(double new_link_twist){
    this->_link_twist = new_link_twist;
};



void Joint::set_world_position(std::array<double,3> new_world_position){
    this->_world_position = new_world_position;
};

void Joint::set_parent_joint(Joint* new_parent_joint){
    this->_parent_joint = new_parent_joint;    
};


void Joint::set_child_joint(Joint* new_child_joint){
    this->_child_joint = new_child_joint;    
};


void Joint::print_joint_info() const {
    std::cout << "[Joint] id: " << _id << std::endl;
    std::cout << "[Joint] link_length: " << _link_length << std::endl;
    std::cout << "[Joint] link_twist: " << _link_twist << std::endl;
    std::cout << "[Joint] link_offset: " << _link_offset << std::endl;
    std::cout << "[Joint] joint_angle: " << _joint_angle << std::endl;

    // 输出 joint_type 为可读字符串
    std::cout << "[Joint] joint_type: ";
    switch (_joint_type) {
        case JOINT0:            // 注意你代码里写的是 J0INT0，建议修正为 JOINT0
            std::cout << "JOINT0";
            break;
        case JOINT_PRISMATIC:
            std::cout << "PRISMATIC";
            break;
        case JOINT_REVOLUTE:
            std::cout << "REVOLUTE";
            break;
        default:
            std::cout << "UNKNOWN";
    }
    std::cout << std::endl;

    // 指针输出地址没问题，若想显示 id 可以改成 parent_joint->_id，但需判空
    std::cout << "[Joint] child_joint: "  << static_cast<void*>(_child_joint)  << std::endl;

    // 手动输出 world_position 的三个分量
    std::cout << "[Joint] world_position: ["
              << _world_position[0] << ", "
              << _world_position[1] << ", "
              << _world_position[2] << "]" << std::endl;
}


void Joint::_joint_initialize(){

    this->_is_initialized = true;

    this->_calculate_rotation_matrix();
    this->_calculate_transformation_matrix();


    if(this->_child_joint == nullptr){
        return;
    }

    // 递归调用子关节的初始化
    this->_child_joint->_joint_initialize();
};




std::array<std::array<double,4>,4> Joint::_compute_world_transform() const {
    // 如果是根关节（没有父关节），它的局部变换矩阵就是世界变换矩阵
    if (_parent_joint == nullptr) {
        return _joint_transformation_matrix;
    }
    // 否则：世界变换 = 父的世界变换 * 本关节的局部变换
    return Matrix_multiply(_parent_joint->_compute_world_transform(),
                           _joint_transformation_matrix);
}


std::array<double,3> Joint::find_world_positions(Joint* base) {
    auto world_T = Matrix_multiply(base->_base_to_world_matrix,_compute_world_transform());

    this->_world_position = { world_T[0][3], world_T[1][3], world_T[2][3] };
    // 齐次变换矩阵的第4列前三个元素就是世界坐标 (x, y, z)
    return { world_T[0][3], world_T[1][3], world_T[2][3] };
}

void Joint::set_base_to_world_matrix(std::array<double,3> position, std::array<std::array<double,3>,3> rotation){
    if(this->_joint_type != Joint_type::JOINT0 ){
        return;
    }

    for(int i = 0; i < 3; i++)
    {
        for(int j = 0; j < 3; j++)
        {
            this->_base_to_world_matrix[i][j] = rotation[i][j];
        } 
    }
    this->_base_to_world_matrix[0][3] = position[0];
    this->_base_to_world_matrix[1][3] = position[1];
    this->_base_to_world_matrix[2][3] = position[2];    
};




void Joint::_calculate_rotation_matrix(){
    std::array<std::array<double, 3>, 3> result = {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}};

    result[0][0] = cos(this->_joint_angle);
    result[0][1] = -sin(this->_joint_angle);

    result[1][0] = sin(this->_joint_angle)*cos(this->_link_twist);
    result[1][1] = cos(this->_joint_angle)*cos(this->_link_twist);
    result[1][2] = -sin(this->_link_twist);
    result[2][0] = sin(this->_joint_angle)*sin(this->_link_twist);
    result[2][1] = cos(this->_joint_angle)*sin(this->_link_twist);
    result[2][2] = cos(this->_link_twist);

    this->_joint_rotation_matrix = result;

};



void Joint::_calculate_transformation_matrix(){
    std::array<std::array<double, 4>, 4> result = {{{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 1}}};

    // 先填充旋转矩阵
    for(int i = 0; i < 3; i++){
        for(int j = 0; j < 3; j++){
            result[i][j] = this->_joint_rotation_matrix[i][j];
        }
    };

    // 再填充平移量
    result[0][3] = this->_link_length;
    result[1][3] = -sin(this->_link_twist)*this->_link_offset;
    result[2][3] = cos(this->_link_twist)*this->_link_offset;

    this->_joint_transformation_matrix = result;
    
};


void Joint::_update_current_joint_parameters(double new_parameter){
    if(this->_joint_type == Joint_type::JOINT_PRISMATIC){
        this->_link_offset += new_parameter;
        return;
    }
    else if(this->_joint_type == Joint_type::JOINT_REVOLUTE){
        this->_joint_angle += new_parameter;
        return;        
    }

    if(this->_joint_type == Joint_type::JOINT0 || this->_child_joint == nullptr){return;};
}
