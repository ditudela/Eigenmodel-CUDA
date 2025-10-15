#ifndef _INTEGRATOR_
#define _INTEGRATOR_

#include <climits>
#include <functional>
#include <cuda_runtime.h>  // CUDA
#include "cublas_v2.h"  // CUBLAS
// #include "../include/Model.hpp"
#include "../include/Trajectory.hpp"

// Forward declarations
// class Trajectory;
class Model;

class Integrator {
    // TODO: Rewrite as template mayhaps
private:
    Model *f;  // A class representing the system to be integrated
    double *y, *y0, *k, *b;  // host pointers pointing to device memory
    double dt;  // step size
    int n;  // state vector length
    size_t size_y;
    cublasHandle_t handle;
    cudaError_t cudaState;
    cublasStatus_t cublasState;

    void rk4(double t, double dt);  // fixed-step stepper
    
public:
    double t_start, t_end, dt_return;
    
    Integrator(cublasHandle_t &handle, Model *f, double *y_h, int n);  // constructor

    ~Integrator();  // destructor
    
    Trajectory integrateTrj(double t_start, double t_end, double dt, int steps);
    void integrateToConvergence(double dt, Trajectory &sol_h, double density,
                                double threshold, std::function<double(cublasHandle_t, const double*)> convergenceDistance,
                                unsigned long max_steps = (ULONG_MAX-1));
    // void integrateToConvergence(double dt, Trajectory &sol_h, double density, double threshold, unsigned long max_steps = (ULONG_MAX-1));
    void updateSystem(double *y_h);
    void resetSystem(double *y_h);
};

#endif