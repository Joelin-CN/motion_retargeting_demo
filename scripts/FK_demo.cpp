#include <iostream>
#include <vector>
#include <string>
#include <algorithm>


#include "matrix_calcu.hpp"
#include "my_arms.hpp"




int main() {

    Joint joint0(0,0,0,10,0,Joint::Joint_type::JOINT0);
    Joint joint1(1,4.5,30,0,0,Joint::Joint_type::JOINT_PRISMATIC);
    Joint joint2(2,3,60,0,45,Joint::Joint_type::JOINT_REVOLUTE);

    //绑定关节
    joint0.set_child_joint(&joint1);
    joint1.set_child_joint(&joint2);
    joint1.set_parent_joint(&joint0);
    joint2.set_parent_joint(&joint1);

    std::array<std::array<double,3>,3> base_pose = {{{1,3,0},{0,5,4},{0,2,0}}};
    std::array<double,3> base_orgin = {1,1,1};
    joint0.set_base_to_world_matrix(base_orgin,base_pose);

    joint0.initialize();
    joint2.find_world_positions(&joint0);
    joint2.print_joint_info();

    return 0;

}
