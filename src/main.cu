// -*- coding: utf-8 -*-
#include <iostream>
#include <string>
#include "../include/Integrator.hpp"
#include "../include/Model.hpp"


int main() {
    const int length = 600;
    const int N = length + 1;
    const double q = 0.99;
    double t_start = 0.0;
    double t_end = 100;
    double dt = 1e-3;
    int steps = 500;
    
    double *pop_h;
    size_t size_pop = N*sizeof(double);
    cudaError_t cudaState;
    cublasStatus_t cublasState;  // used to check status after cublas library calls
    cublasHandle_t handle;  // cublas handle
    
    // Generate initial population
    cudaState = cudaMallocHost((double**)&pop_h, size_pop);
    if (cudaState != cudaSuccess) {
        std::cout << "Host memory allocation failed miserably.\n";
        return EXIT_FAILURE;
    }
    memset(pop_h, 0, size_pop);
    pop_h[0] = 1.0;
    
    // Instantiate cublas handle
    cublasState = cublasCreate(&handle);
    if (cublasState != CUBLAS_STATUS_SUCCESS) {
        std::cout << "Failed to initiate cuBLAS handle\n";
        return EXIT_FAILURE;
    }
    
    // filename = trajectory_len_{len}_q_{q}.txt
    std::string filename = "trajectory_len_";
    filename.append(std::to_string(length));
    filename.append("_q_");
    filename.append(std::to_string(q));
    filename.append(".txt");
    
    Model Eigen(handle, length, q);
    Integrator integrator(handle, &Eigen, pop_h, N);
    
    Trajectory sol = integrator.integrateTrj(t_start, t_end, dt, steps);
    
    sol.toFile(filename);
    
    // Cleanup
    cublasDestroy(handle);
    cudaFree(pop_h);
    
    return EXIT_SUCCESS;
}
