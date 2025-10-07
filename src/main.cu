// -*- coding: utf-8 -*-
#include <iostream>
#include "../include/Integrator.hpp"
#include "../include/Model.hpp"


int main() {
    const int length = 10;
    const int N = length + 1;
    const double q = 0.99;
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
    
    T_Span t_span = {0.0, 10.0, 10+1};
    
    cublasState = cublasCreate(&handle);
    
    Model Eigen(handle, length, q);
    Integrator integrator(handle, &Eigen, pop_h, N, 1e-3, t_span);
    
    Trajectory sol = integrator.integrateTrj();
    sol.print();
    
    cublasDestroy(handle);
    
    return EXIT_SUCCESS;
}
