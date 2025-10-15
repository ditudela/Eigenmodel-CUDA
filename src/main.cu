// -*- coding: utf-8 -*-
#include <iostream>
#include <string>
#include <memory>
#include "../include/Integrator.hpp"
#include "../include/Model.hpp"
#include <functional>


int main() {
    // Model configuration
    const int length = 400;
    const double q = 0.999999;
    const double q0 =  0.999999;  // used for catastrophe calculation
    
    double t_start = 0.0;
    double t_end = 15;
    double dt = 1e-3;
    int steps = 500;
    double density = 10.0;
    double threshold = 1e-8;
    
    // Integrator configuration
    std::string mode = "full";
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
    
    std::string filename = mode + "_trajectory_len_" + std::to_string(length) + 
        "_q_" + std::to_string(q).substr(0,4) + ".txt";
    
    // TODO: find out how a smart pointer would fit here
    Trajectory *sol = nullptr;
    
    if (mode == "full") {
        // Instantiate model and integrator
        Model Eigen(handle, length, q);
        Integrator integrator(handle, &Eigen, pop_h, N);
        sol = new Trajectory(integrator.integrateTrj(t_start, t_end, dt, steps));
        
        std::string filename = mode + "_trajectory_len_" + std::to_string(length) + 
        "_q_" + std::to_string(q).substr(0,4) + ".txt";
        
        if (store) sol->toFile(filename);
        delete[] sol;
        
    } else if (mode == "master"){
        // Instantiate model and integrator
        Model Eigen(handle, length, q);
        Integrator integrator(handle, &Eigen, pop_h, N);
        sol = new Trajectory(1);  // Store only master sequence
        // bind norm function
        std::function<double(cublasHandle_t, const double*)> checkNorm = std::bind(&Model::getNorm, &Eigen, _1, _2);
        // integrate
        integrator.integrateToConvergence(dt, *sol, density, threshold, checkNorm);
        // Store system state at final time
        integrator.updateSystem(pop_h);
        Trajectory final_pop((sol.t)->back(), pop_h, 1, N, TrajectoryFromHost);
        final_pop.toFile(std::string("Final_pop.txt"));
        
        std::string filename = mode + "_trajectory_len_" + std::to_string(length) + 
        "_q_" + std::to_string(q).substr(0,4) + ".txt";
        
        if (store) sol->toFile(filename);
        delete[] sol;
        
    } else if (mode == "catastrophe") {
        
        sol = new Trajectory(1);
        Trajectory* catastrophe = new Trajectory(N);
        std::vector<double> qrange;
        int num = 100;
        for (int i=0; i<=num; i++) {
            qrange.push_back((q*i + q0*(num-i))/num);
        }
        for (double qi : qrange) {
            std::cout << "q = " << qi;
            memset(pop_h, 0, size_pop);
            pop_h[0] = 1.0;
            Model Eigen(handle, length, qi);
            Integrator integrator(handle, &Eigen, pop_h, N);
            integrator.integrateToConvergence(dt, *sol, density, threshold);
            integrator.updateSystem(pop_h);
            catastrophe->append(&qi, pop_h, 1, TrajectoryFromHost);
        }
        std::string filename = mode + "_len_" + std::to_string(length) + ".txt";
        if (store) catastrophe->toFile(filename);
        delete[] catastrophe;
        delete[] sol;
    }

    // Cleanup
    cublasDestroy(handle);
    cudaFree(pop_h);
    return EXIT_SUCCESS;
}
