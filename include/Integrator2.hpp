#ifndef _INTEGRATOR_
#define _INTEGRATOR_

#include <climits>
#include <cuda_runtime.h>  // CUDA
#include "cublas_v2.h"  // CUBLAS
#include "../include/Trajectory.hpp"

class Model {
public:
    virtual void operator() (cublasHandle_t handle, const double *y, double *dydx, double t) = 0;
};


class Stepper {
public:
    virtual void step(double x, double h, double *y, double *dydx) = 0;
private:
    Model &f;
    int n;
    size_t size_y;
    cudaError_t cudaState;           // CUDA error codes
    cublasStatus_t cublasState;      // cuBLAS error codes
    cublasHandle_t &handle;          // cuBLAS handler
};


class Integrator {
public:
    Integrator(cublasHandle_t &handle, Model &f, double *y_h, int n);
    
    ~Integrator();
    
    Trajectory integrateTrj(double t_start, double t_end, double dt, int steps);
    void integrateToConvergence(double t_start, double dt, Trajectory &sol_h, double density,
                                double threshold, unsigned long max_steps = ULONG_MAX);
    void pythagorean(double t_start, double dt, Trajectory &sol_h, double density,
                                double threshold, unsigned long max_steps = ULONG_MAX);
    void systemToHost(double *y_h, double t_h = -1);
    void systemToDevice(double *y_h);
protected:
    Model &f;                        // Model
    double *y, *y0, *dydx;           // State vector, derivative
    double x;                        // Independent variable
    int n;                           // State vector lenght
    size_t size_y;                   // State vector size
    Stepper &stepper;                // Stepper object
    double h, hmin, hmax;            // Step size
    unsigned long nstep, nok, nbad;  // Step counters
    double EPS;                      // epsilon
    cudaError_t cudaState;           // CUDA error codes
    cublasStatus_t cublasState;      // cuBLAS error codes
    cublasHandle_t &handle;          // cuBLAS handler
    Trajectory &out;                 // Output
    
    virtual double distanceToConvergence() = 0;  // distance to convergence
};


class RK4 : public Integrator {
protected:
    double *k, *b;
    
    void step(double x, double dt, double *dydx);
    void dy(double x, double dt, double *dydx);
    double distanceToConvergence();
    bool stateChanged(const double *dydx, bool *comp_d);  // y, dy, comp_d, n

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
