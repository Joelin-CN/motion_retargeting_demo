#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <array>



/*
* @brief 打印矩阵内容
* @param matrix 指向矩阵的指针
*/
void Matrix_print(const std::array<std::array<double, 3>, 3> *matrix);
void Matrix_print(const std::array<std::array<double, 4>, 4> *matrix);
/*
* @brief 矩阵加法运算
* @param matrix1 指向第一个矩阵的指针
* @param matrix2 指向第二个矩阵的指针
* @param result 指向结果矩阵的指针
*/
void Matrix_add(const std::array<std::array<double, 3>, 3> *matrix1, const std::array<std::array<double, 3>, 3> *matrix2, 
                std::array<std::array<double, 3>, 3> &result);
void Matrix_add(const std::array<std::array<double, 4>, 4> *matrix1, const std::array<std::array<double, 4>, 4> *matrix2, 
                std::array<std::array<double, 4>, 4> &result);
/*
* @brief 矩阵乘法运算
* @param matrix1 指向第一个矩阵的指针
* @param matrix2 指向第二个矩阵的指针
* @param result 指向结果矩阵的指针
*/
void Matrix_multiply(const std::array<std::array<double, 3>, 3> *matrix1, const std::array<std::array<double, 3>, 3> *matrix2, 
                std::array<std::array<double, 3>, 3> &result);
void Matrix_multiply(const std::array<std::array<double, 4>, 4> *matrix1, const std::array<std::array<double, 4>, 4> *matrix2, 
                std::array<std::array<double, 4>, 4> &result);
std::array<std::array<double,4>,4> Matrix_multiply(const std::array<std::array<double,4>,4>& A,
                const std::array<std::array<double,4>,4>& B);                  
/*
* @brief 矩阵转置运算
* @param matrix 指向矩阵的指针
* @param result 指向结果矩阵的指针
*/
void Matrix_transpose(const std::array<std::array<double, 3>, 3> *matrix, std::array<std::array<double, 3>, 3> &result);
void Matrix_transpose(const std::array<std::array<double, 4>, 4> *matrix, std::array<std::array<double, 4>, 4> &result);











