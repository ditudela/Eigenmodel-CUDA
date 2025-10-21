#ifndef _INTEGRATOR_
#define _INTEGRATOR_

#include <climits>
#include <cuda_runtime.h>  // CUDA
#include "cublas_v2.h"  // CUBLAS
#include "../include/Trajectory.hpp"

class Model {
public:
    virtual void operator() (cublasHandle_t handle, const double *y, double *dy, double t) = 0;
};

class Integrator {
protected:
    Model *f;
    double *y;                   // State vector
    double t;
    int n;                       // State vector lenght
    size_t size_y;               // State vector size
    cudaError_t cudaState;       // CUDA error codes
    cublasStatus_t cublasState;  // cuBLAS error codes
    cublasHandle_t handle;       // cuBLAS handler
    
    virtual void step(double t, double dt, double *dy) = 0;
    virtual double distanceToConvergence() = 0;  // distance to convergence
    
public:
    
    Integrator(cublasHandle_t &handle, Model *f, double *y_h, int n);
    
    ~Integrator();
    
    Trajectory integrateTrj(double t_start, double t_end, double dt, int steps);
    void integrateToConvergence(double t_start, double dt, Trajectory &sol_h, double density,
                                double threshold, unsigned long max_steps = ULONG_MAX);
    void pythagorean(double t_start, double dt, Trajectory &sol_h, double density,
                                double threshold, unsigned long max_steps = ULONG_MAX);
    void systemToHost(double *y_h, double t_h = -1);
    void systemToDevice(double *y_h);
};

class RK4 : public Integrator {
protected:
    double *y0, *k, *b;
    
    void step(double t, double dt, double *dy);
    void dy(double t, double dt, double *dy);
    double distanceToConvergence();
    bool stateChanged(const double *dy, bool *comp_d);  // y, dy, comp_d, n

public:
    RK4(cublasHandle_t &handle, Model *f, double *y_h, int n);
    ~RK4();
};

class RK4strict : public RK4 {
protected:
    double distanceToConvergence();
public:
    RK4strict(cublasHandle_t &handle, Model *f, double *y_h, int n);
};

#endif
