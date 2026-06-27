# 指定cmake的最低版本要求
cmake_minimum_required(VERSION 3.20)


# 设置工程名字叫demo01
# 对应windows下边的.sln解决方案
project(motion_retargeting_demo)


#指定这个项目使用 C++17 标准来编译
set(CMAKE_CXX_STANDARD 17)
#表示“必须使用我指定的 C++17”。如果编译器不支持 C++17，CMake 会直接报错，而不是偷偷降级成别的标准。
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ./lib/static)   # 静态库输出目录
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ./lib/dynamic)   # 动态库输出目录
set(EXECUTABLE_OUTPUT_PATH ./bin)           # 指定最后的可执行文件的输出目录



# message函数可以在终端打印信息
#这里的PROJECT_BINARY_DIR是一个宏，意思是你在哪个目录里边使用make命令，这个宏就是对应的那个目录
# STATUS关键字会让 CMake 用状态信息格式输出
message(STATUS "PROJECT_BINARY_DIR = ${PROJECT_BINARY_DIR}")



#生成静态库
add_library(matrix_calcu STATIC ./src/utils/src/matrix_calcu.cpp)
target_include_directories(matrix_calcu PUBLIC ${CMAKE_SOURCE_DIR}/src/utils/inc)

add_library(my_arms STATIC ./src/retargeting/src/my_arms.cpp)
target_include_directories(my_arms PUBLIC ${CMAKE_SOURCE_DIR}/src/retargeting/inc)
target_link_libraries(my_arms PUBLIC matrix_calcu)


#生成对应的可执行文件，对应windows下边的.proj
add_executable(FK_demo ./scripts/FK_demo.cpp)


#添加头文件路径
#PRIVATE表示仅供demo01使用，其他项目无法链接
target_link_libraries(FK_demo PRIVATE matrix_calcu my_arms)



















