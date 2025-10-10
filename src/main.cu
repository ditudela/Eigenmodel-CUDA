// -*- coding: utf-8 -*-
#include <iostream>
#include <string>
#include <memory>
#include "../include/Integrator.hpp"
#include "../include/Model.hpp"


int main() {
    // Model configuration
    const int length = 400;
    const double q = 0.99;
    
    
    double t_start = 0.0;
    double t_end = 10;
    double dt = 1e-3;
    int steps = 500;
    double density = 10.0;
    double threshold = 1e-10;
    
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
    
    // Instantiate model and integrator
    Model Eigen(handle, length, q);
    Integrator integrator(handle, &Eigen, pop_h, N);
    
    std::string filename = mode + "_trajectory_len_" + std::to_string(length) + 
        "_q_" + std::to_string(q).substr(0,4) + ".txt";
    
    // TODO: find out how a smart pointer would fit here
    Trajectory *sol = nullptr;
    
    if (mode == "full") {
        sol = new Trajectory(integrator.integrateTrj(t_start, t_end, dt, steps));
    } else if (mode == "master"){
        sol = new Trajectory(1);  // Solop guarda la maestra
        integrator.integrateToConvergence(dt, *sol, density, threshold);
        integrator.updateSystem(pop_h);
        double t[] = {0};
        Trajectory final_pop(t, pop_h, 1, N, TrajectoryFromHost);
        final_pop.toFile(std::string("Final_pop.txt"));
    }
    
    if (store) sol->toFile(filename);

    // Cleanup
    cublasDestroy(handle);
    cudaFree(pop_h);
    delete sol;
    return EXIT_SUCCESS;
}
