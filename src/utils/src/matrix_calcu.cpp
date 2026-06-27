#include "matrix_calcu.hpp"
#include <iostream>
#include <cmath>




void Matrix_print(const std::array<std::array<double, 3>, 3> *matrix){

    if(matrix == nullptr){
        std::cout << "[matrix_calcu] Matrix_print: Current matrix is nullptr" << std::endl;
        return;
    }

    for(auto &row : *matrix){
        for(auto &element : row){
            std::cout << element << " ";
        }
        std::cout << std::endl;
    }
};

void Matrix_print(const std::array<std::array<double, 4>, 4> *matrix){
    if(matrix == nullptr){
        std::cout << "[matrix_calcu] Matrix_print:Current matrix is nullptr" << std::endl;
        return;
    }

    for(auto &row : *matrix){
        for(auto &element : row){
            std::cout << element << " ";
        }
        std::cout << std::endl;
    }
};






void Matrix_add(const std::array<std::array<double, 3>, 3> *matrix1, const std::array<std::array<double, 3>, 3> *matrix2, 
                std::array<std::array<double, 3>, 3> &result){
    if(matrix1 == nullptr || matrix2 == nullptr ){
       std::cout << "[matrix_calcu] Matrix_add: Current matrix is nullptr" << std::endl;
        return;   
    };
                              
    for(int i = 0; i<3; i++ ){
        for(int j = 0; j<3; j++){

            result [i][j] = (*matrix1)[i][j] + (*matrix2)[i][j];
        }
    }
};

void Matrix_add(const std::array<std::array<double, 4>, 4> *matrix1, const std::array<std::array<double, 4>, 4> *matrix2, 
                std::array<std::array<double, 4>, 4> &result){
    if(matrix1 == nullptr || matrix2 == nullptr ){
        std::cout << "[matrix_calcu] Matrix_add: Current matrix is nullptr" << std::endl;
        return;   
    };                                
    for(int i = 0; i<4; i++ ){ 
        for(int j = 0; j<4; j++){
            result [i][j] = (*matrix1)[i][j] + (*matrix2)[i][j];    
        }
    }
};





void Matrix_multiply(const std::array<std::array<double, 3>, 3> *matrix1, const std::array<std::array<double, 3>, 3> *matrix2, 
                std::array<std::array<double, 3>, 3> &result){

    std::array<std::array<double, 3>, 3> _result = {{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}}};
                    
    if(matrix1 == nullptr || matrix2 == nullptr ){
        std::cout << "[matrix_calcu] Matrix_multiply: Current matrix is nullptr" << std::endl;
        return;   
    };
    for(int i = 0; i<3; i++ ){
        for(int j = 0; j<3; j++){
            for(int k = 0; k<3; k++){
                _result[i][j] += (*matrix1)[i][k] * (*matrix2)[k][j];
            }
        }
    }                
    result = _result;
};

void Matrix_multiply(const std::array<std::array<double, 4>, 4> *matrix1, const std::array<std::array<double, 4>, 4> *matrix2, 
                std::array<std::array<double, 4>, 4> &result){

    std::array<std::array<double, 4>, 4> _result = {{{0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}}};

    if(matrix1 == nullptr || matrix2 == nullptr ){
        std::cout << "[matrix_calcu] Matrix_multiply: Current matrix is nullptr" << std::endl;
        return;   
    }
    for(int i = 0; i<4; i++ ){
        for(int j = 0; j<4; j++){
            for(int k = 0; k<4; k++){
                _result[i][j] += (*matrix1)[i][k] * (*matrix2)[k][j];
            }
        }
    }                
    result = _result;                
};


std::array<std::array<double,4>,4> Matrix_multiply(
    const std::array<std::array<double,4>,4>& A,
    const std::array<std::array<double,4>,4>& B)
{
    std::array<std::array<double,4>,4> C{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k)
                C[i][j] += A[i][k] * B[k][j];
    return C;
}


void Matrix_transpose(const std::array<std::array<double, 3>, 3> *matrix, std::array<std::array<double, 3>, 3> &result){
    if(matrix == nullptr){
        std::cout << "[matrix_calcu] Matrix_transpose: Current matrix is nullptr" << std::endl;
        return;   
    }
    for(int i = 0; i<3; i++ ){
        for(int j = 0; j<3; j++){
            result[j][i] = (*matrix)[i][j];   
        }   
    }
};

void Matrix_transpose(const std::array<std::array<double, 4>, 4> *matrix, std::array<std::array<double, 4>, 4> &result){
    if(matrix == nullptr){
        std::cout << "[matrix_calcu] Matrix_transpose: Current matrix is nullptr" << std::endl;
        return;   
    }
    for(int i = 0; i<4; i++ ){
        for(int j = 0; j<4; j++){
            result[j][i] = (*matrix)[i][j];   
        }   
    }   
};






















