// -*- coding: utf-8 -*-
#include <iostream>
#include <string>
#include "../include/Integrator.hpp"
#include "../include/Model.hpp"


int main() {
    const int length = 1000;
    const double q = 0.99;
    T_Span t_span = {0.0, 100.0, 1000};  // t_start, t_end, steps
    
    const int N = length + 1;
    double *pop_h;
    size_t size_pop = N*sizeof(double);
    cudaError_t cudaState;
    cublasStatus_t cublasState;  // used to check status after cublas library calls
    cublasHandle_t handle;  // cublas handle
    
    cudaState = cudaMallocHost((void**)&pop_h, size_pop);
    if (cudaState != cudaSuccess) {
        std::cout << "Host memory allocation failed miserably.\n";
        return EXIT_FAILURE;
    }
    memset(pop_h, 0, size_pop);
    pop_h[0] = 1.0;
    
    
    cublasState = cublasCreate(&handle);
    if (cublasState != CUBLAS_STATUS_SUCCESS) {
        std::cout << "Failed to initiate cuBLAS handle\n";
        return EXIT_FAILURE;
    }
    
    Model Eigen(handle, length, q);
    Integrator integrator(handle, &Eigen, pop_h, N, 1e-3, t_span);
    
    Trajectory sol = integrator.integrateTrj();
    
    sol.toFile(std::string("datoscuda.txt"));
    
    cublasDestroy(handle);
    
    return EXIT_SUCCESS;
}
