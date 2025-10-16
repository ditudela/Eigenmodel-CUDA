// -*- coding: utf-8 -*-
#include <iostream>
#include <string>
#include "../include/Model.hpp"


int main0() {
    // Model configuration
    const int length = 400;
    const double q = 0.999999;
    const double q0 = 0.99;  // used for catastrophe calculation
    
    double t_start = 0.0;
    double t_end = 1000;
    double dt = 1e-3;
    int steps = 10000;
    double density = 10.0;
    double threshold = 1e-8;
    
    // Integrator configuration
    std::string mode = "master";
    bool store = true;
    
    // Setup
    const int N = length + 1;  // Number of hamming classes
    double *pop_h;  // host population vector
    size_t size_pop = N*sizeof(double);
    cudaError_t cudaState;
    cublasStatus_t cublasState;  // used to check status after cublas library calls
    cublasHandle_t handle;  // cublas handle
    
    // Generate initial population on non pageable memory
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
    
    Trajectory *sol = nullptr;
    
    if (mode == "full") {
        // Instantiate model and integrator
        Eigen eigen(handle, length, q);
        RK4 integrator(handle, &eigen, pop_h, N);
        sol = new Trajectory(integrator.integrateTrj(t_start, t_end, dt, steps));
        
        std::string filename = mode + "_trajectory_len_" + std::to_string(length) + 
        "_q_" + std::to_string(q) + ".txt";
        
        if (store) sol->toFile(filename);
        delete sol;
        
    } else if (mode == "master"){
        // Instantiate model and integrator
        Eigen eigen(handle, length, q);
        RK4strict integrator(handle, &eigen, pop_h, N);
        sol = new Trajectory(1);  // Solo guarda la maestra
        integrator.integrateToConvergence(t_start, dt, *sol, density, threshold);
        integrator.systemToHost(pop_h);
        double t[] = {0};
        Trajectory final_pop(t, pop_h, 1, N, TrajectoryFromHost);
        final_pop.toFile(std::string("Final_pop.txt"));
        
        std::string filename = mode + "_trajectory_len_" + std::to_string(length) + 
        "_q_" + std::to_string(q) + ".txt";
        
        if (store) sol->toFile(filename);
        delete sol;
        
    } else if (mode == "catastrophe") {
        
        sol = new Trajectory(1);
        Trajectory* catastrophe = new Trajectory(N);
        std::vector<double> qrange;
        int num = 100;
        for (int i=0; i<=num; i++) {
            qrange.push_back((q*i + q0*(num-i))/num);
        }
        for (double qi : qrange) {
            memset(pop_h, 0, size_pop);
            pop_h[0] = 1.0;
            Eigen eigen(handle, length, qi);
            RK4strict integrator(handle, &eigen, pop_h, N);
            integrator.integrateToConvergence(t_start, dt, *sol, density, threshold);
            integrator.systemToHost(pop_h);
            catastrophe->append(&qi, pop_h, 1, TrajectoryFromHost);
        }
        std::string filename = mode + "_len_" + std::to_string(length) + ".txt";
        if (store) catastrophe->toFile(filename);
        delete catastrophe;
    }

    // Cleanup
    cublasDestroy(handle);
    cudaFree(pop_h);
    return EXIT_SUCCESS;
}

int main() {
    Trajectory base("full_trajectory_len_400_q_0.999999.txt");
    
    // Model configuration
    const int length = 400;
    const double q = 0.999999;
    const double q0 = 0.99;  // used for catastrophe calculation
    
    double t_start = 0.0;
    double t_end = 1000;
    double dt = 1e-3;
    int steps = 10000;
    double density = 10.0;
    double threshold = 1e-8;
    
    // Integrator configuration
    std::string mode = "master";
    bool store = true;
    
    // Setup
    const int N = length + 1;  // Number of hamming classes
    double *pop_h;  // host population vector
    size_t size_pop = N*sizeof(double);
    cudaError_t cudaState;
    cublasStatus_t cublasState;  // used to check status after cublas library calls
    cublasHandle_t handle;  // cublas handle
    
    // Generate initial population on non pageable memory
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
    
    Eigen eigen(handle, length, q);
    RK4strict integrator(handle, &eigen, pop_h, N);
    
    cublasDestroy(handle);
    cudaFree(pop_h);
    return EXIT_SUCCESS;
}
