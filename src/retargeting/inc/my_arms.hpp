#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <array>
#include <math.h>

#include "matrix_calcu.hpp"




class Joint {
    public:

        enum Joint_type{
            JOINT0,
            JOINT_PRISMATIC,
            JOINT_REVOLUTE
        };



        /*
        * @brief 构造函数
        * @param 名称，关节名称
        * @param 世界坐标，关节的世界坐标等
        */  
        Joint(int id , double link_length, 
              double link_twist, double link_offset,  double joint_angle, Joint_type j_t);

        /*
        * @brief 求解当前关节的世界坐标
        * @param 基底关节
        * @return 世界坐标数组，包含x, y, z坐标
        */
        std::array<double,3> find_world_positions(Joint* base);

        /*
        * @brief 初始化关节
        * @return 初始化状态，true表示初始化成功，false表示初始化失败
        * @warning 请使用Joint0来初始化
        */
        bool initialize();

        /*
        * @brief 更新所有的关节参数,并更新旋转矩阵和变换矩阵，注意填入的值为变化值，数组的下标为关节编号，地杆请注意设置为0
        * @param 新的关节变化的偏移量或者新的关节变化的角度
        * @warning 上限为128个关节，否则会报错
        */    
        void update_all_joints_status(std::array<double,128> new_joints_status);
        /*
        * @brief 更新当前关节的参数
        * @param 新的关节参数
        * @warning 上限为128个关节，否则会报错
        */
        void update_single_joint_status(double new_joint_status);
        /*
        * @brief 只更新连杆的长度
        * @param 新的连杆的长度
        */
        void update_link_length(double new_link_length);
        /*
        * @brief 只更新连杆的扭转角度
        * @param 新的连杆的扭转角度
        */
        void update_link_twist(double new_link_twist);
        /*
        * @brief 设置世界坐标
        * @warning 仅限于设置Joint0的world_position
        */    
        void set_world_position(std::array<double,3> new_world_position);
        /*
        * @brief 设置基座到世界坐标系的变换矩阵
        * @param 位置，旋转矩阵   
        * @warning 仅限于设置Joint0的base_to_world_matrix
        */
        void set_base_to_world_matrix(std::array<double,3> position, std::array<std::array<double,3>,3> rotation);   
        /*
        * @brief 设置父关节
        * @param 父关节
        */
        void set_parent_joint(Joint* new_parent_joint);
        /*
        * @brief 设置子关节
        * @param 子关节
        */
        void set_child_joint(Joint* new_child_joint);
        /*
        * @brief 打印当前关节信息
        */
        void print_joint_info() const;    



    private:
        int _id = 0;
        Joint_type _joint_type;
        std::array<double,3> _world_position = {0.0 ,0.0 ,0.0 };
        double _link_length;
        double _link_twist;
        double _link_offset;
        double _joint_angle;
        Joint* _child_joint = nullptr;
        Joint* _parent_joint = nullptr;   
        bool _is_initialized = false;

        std::array<std::array<double,4>,4> _base_to_world_matrix = {{{1.0, 0.0, 0.0, 0.0},
                                                                     {0.0, 1.0, 0.0, 0.0},     
                                                                     {0.0, 0.0, 1.0, 0.0},
                                                                     {0.0, 0.0, 0.0, 1.0}}};       


        std::array<std::array<double,3>,3> _joint_rotation_matrix = {{{1.0, 0.0, 0.0}, 
                                                                      {0.0, 1.0, 0.0}, 
                                                                      {0.0, 0.0, 1.0}}};

        std::array<std::array<double,4>,4> _joint_transformation_matrix = {{{1.0, 0.0, 0.0, 0.0},
                                                                            {0.0, 1.0, 0.0, 0.0},     
                                                                            {0.0, 0.0, 1.0, 0.0},
                                                                            {0.0, 0.0, 0.0, 1.0}}};  

        /*
        * @brief 递归初始化关节
        */    
        void _joint_initialize();
        /*
        * @brief 计算关节的旋转矩阵
        */
        void _calculate_rotation_matrix();
        /*
        * @brief 计算关节的变换矩阵
        */
        void _calculate_transformation_matrix();
        /*
        * @brief 更新当前关节参数
        * @param 新的关节参数
        */
        void _update_current_joint_parameters(double new_parameter);
        /*
        * @brief 计算当前关节的世界变换矩阵
        */
        std::array<std::array<double, 4>, 4> _compute_world_transform() const;
};










