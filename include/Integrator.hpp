#ifndef _INTEGRATOR_
#define _INTEGRATOR_

#include <limits>
#include <iostream>
#include <vector>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <new>  // bad_alloc exception
#include <cuda_runtime.h>  // CUDA
#include "cublas_v2.h"  // CUBLAS
#include "../include/Trajectory.hpp"

// Forward declarations
void __global__ Ddvv(double*, const double*, int);
void __global__ compv(const double*, const double*, bool*, int);
void __global__ prepare_sk(int, const double*, const double*, const double*, double,
                          double, double*);
void __global__ calculate_dense(double, int, double*, double*, double*, double*, double*,
                     double*, double*, double*, double*, double*, double*,
                     double*, double*);
void __host__ printDV(const DevVector<double> &);

////////////////////////////////// STEPPERS ////////////////////////////////////
class StepperBase {
public:
    StepperBase(cublasHandle_t &handle, DevVector<double> &y, DevVector<double> &dydx,
            double &x, double atol, double rtol) :
    handle(handle), y(y), n(y.length), dydx(dydx), yout(n), yerr(n),
    x(x), atol(atol), rtol(rtol) { }

    double hdid, hnext;
protected:
    int n;                      // length of state vector
    DevVector<double> &y, &dydx;       // Device vectors
    DevVector<double> yout, yerr;
    double &x;
    double xold;                // Used for dense output
    double EPS;                 // Epsilon
    double atol, rtol;          // Absolute and relative tolerances
    cudaError_t cudaState;      // CUDA error codes
    cublasStatus_t cublasState; // cuBLAS error codes
    cublasHandle_t &handle;     // cuBLAS handler
};

template <typename D>
class  StepperDopr5 : public StepperBase {
    /*
    Dormand-Prince fifth-order Runge-Kutta step with monitoring of local
    truncation error to ensure accuracy and adjust stepsize.
    */
public:
    StepperDopr5(cublasHandle_t &handle, D &df, DevVector<double> &y, DevVector<double> &dydx,
                 double &x, double atol, double rtol);
    void step(const double htry);
    void dy(const double h);
    void prepare_dense(const double h);
    void save_dense(Trajectory &out, const double x, const double h);
    using Dtype = D;  // Make the type of df available to Integrator.
private:
    D &df;
    DevVector<double> k2, k3, k4, k5, k6;
    DevVector<double> rcont1, rcont2, rcont3, rcont4, rcont5;
    DevVector<double> dydxnew, sk;
    DevVector<double> yinterp, ytemp;

    double oosqrtn;  // 1/sqrt(n), aka: "One Over sqrt of n"

    double error();
    struct Controller {
        double hnext, errold;
        bool reject;
        Controller();
        bool success(const double err, double &h);
    };
    Controller controller;
};

template <class D>
StepperDopr5<D>::StepperDopr5(cublasHandle_t &handle, D &df, DevVector<double> &y,
                           DevVector<double> &dydx, double &x, double atol,
                           double rtol) :
    StepperBase(handle, y, dydx, x, atol, rtol), df(df), k2(n), k3(n), k4(n),
    k5(n), k6(n), rcont1(n), rcont2(n), rcont3(n), rcont4(n), rcont5(n),
    dydxnew(n), sk(n), yinterp(n), ytemp(n)
{
    EPS = std::numeric_limits<double>::epsilon();
    oosqrtn = 1/std::sqrt(n);
}

template <class D>
void StepperDopr5<D>::step(const double htry) {
    // /*DEBUG*/static int dispair = 0;
    // /*DEBUG*/++dispair;
    // Set h to initial step size
    double h = htry;
    // /*DEBUG*/if (dispair % 500 == 0) std::cout << "h: " << h << "\n";
    while (true) {
        dy(h);  // Take a step
        double err = error();  // Evaluate accuracy
        if (controller.success(err, h)) break;  // break if step is sucessfull
        // raise exception if step is virtually zero
        if (std::abs(h) <= std::abs(x)*EPS) {
            throw std::runtime_error("stepsize underflow in StepperDopr5");
        }
        // std::cout << "DEBUG: rejected\n";
        // Step rejected, try again with h adjusted by controller
    }
    // Step successfull (yay!)
    prepare_dense(h);
    // Reuse last derivative evaluation for next step.
    dydx = dydxnew;
    y = yout;
    // Used for output
    xold = x;
    x += (hdid=h);
    hnext = controller.hnext;
}

template <class D>
void StepperDopr5<D>::dy(const double h) {
    /*
    Does the six steps plus the seventh FSAL step, and
    computes y(n+1) and the error.
    */
    static const double c2=0.2,c3=0.3,c4=0.8,c5=8.0/9.0,a21=0.2,a31=3.0/40.0,
    a32=9.0/40.0,a41=44.0/45.0,a42=-56.0/15.0,a43=32.0/9.0,a51=19372.0/6561.0,
    a52=-25360.0/2187.0,a53=64448.0/6561.0,a54=-212.0/729.0,a61=9017.0/3168.0,
    a62=-355.0/33.0,a63=46732.0/5247.0,a64=49.0/176.0,a65=-5103.0/18656.0,
    a71=35.0/384.0,a73=500.0/1113.0,a74=125.0/192.0,a75=-2187.0/6784.0,
    a76=11.0/84.0,e1=71.0/57600.0,e3=-71.0/16695.0,e4=71.0/1920.0,
    e5=-17253.0/339200.0,e6=22.0/525.0,e7=-1.0/40.0;
    double alpha;
    // First step
    ytemp = y;
    alpha = h*a21;
    cublasDaxpy(handle, n, &alpha, dydx.ptr, 1, ytemp.ptr, 1);
    df(handle, x + c2*h, ytemp, k2);
    // Second step
    ytemp = y;
    alpha = h*a31;
    cublasDaxpy(handle, n, &alpha, dydx.ptr, 1, ytemp.ptr, 1);
    alpha = h*a32;
    cublasDaxpy(handle, n, &alpha, k2.ptr, 1, ytemp.ptr, 1);
    df(handle, x + c3*h, ytemp, k3);
    // Third step
    ytemp = y;
    alpha = h*a41;
    cublasDaxpy(handle, n, &alpha, dydx.ptr, 1, ytemp.ptr, 1);
    alpha = h*a42;
    cublasDaxpy(handle, n, &alpha, k2.ptr, 1, ytemp.ptr, 1);
    alpha = h*a43;
    cublasDaxpy(handle, n, &alpha, k3.ptr, 1, ytemp.ptr, 1);
    df(handle, x + c4*h, ytemp, k4);
    // Fourth step
    ytemp = y;
    alpha = h*a51;
    cublasDaxpy(handle, n, &alpha, dydx.ptr, 1, ytemp.ptr, 1);
    alpha = h*a52;
    cublasDaxpy(handle, n, &alpha, k2.ptr, 1, ytemp.ptr, 1);
    alpha = h*a53;
    cublasDaxpy(handle, n, &alpha, k3.ptr, 1, ytemp.ptr, 1);
    alpha = h*a54;
    cublasDaxpy(handle, n, &alpha, k4.ptr, 1, ytemp.ptr, 1);
    df(handle, x + c5*h, ytemp, k5);
    // Fifth step
    ytemp = y;
    alpha = h*a61;
    cublasDaxpy(handle, n, &alpha, dydx.ptr, 1, ytemp.ptr, 1);
    alpha = h*a62;
    cublasDaxpy(handle, n, &alpha, k2.ptr, 1, ytemp.ptr, 1);
    alpha = h*a63;
    cublasDaxpy(handle, n, &alpha, k3.ptr, 1, ytemp.ptr, 1);
    alpha = h*a64;
    cublasDaxpy(handle, n, &alpha, k4.ptr, 1, ytemp.ptr, 1);
    alpha = h*a65;
    cublasDaxpy(handle, n, &alpha, k5.ptr, 1, ytemp.ptr, 1);
    double xph = x+h;
    df(handle, xph, ytemp, k6);
    // Sixth step Accumulate increments with proper weights.
    // Will also be first evaluation for next step.
    yout = y;
    alpha = h*a71;
    cublasDaxpy(handle, n, &alpha, dydx.ptr, 1, yout.ptr, 1);
    alpha = h*a73;
    cublasDaxpy(handle, n, &alpha, k3.ptr, 1, yout.ptr, 1);
    alpha = h*a74;
    cublasDaxpy(handle, n, &alpha, k4.ptr, 1, yout.ptr, 1);
    alpha = h*a75;
    cublasDaxpy(handle, n, &alpha, k5.ptr, 1, yout.ptr, 1);
    alpha = h*a76;
    cublasDaxpy(handle, n, &alpha, k6.ptr, 1, yout.ptr, 1);
    df(handle, xph, yout, dydxnew);
    // Estimate error as difference between fourth- and fifth-order methods.
    cudaMemset(yerr.ptr, 0, yerr.bitsize);
    alpha = h*e1;
    cublasDaxpy(handle, n, &alpha, dydx.ptr, 1, yerr.ptr, 1);
    alpha = h*e3;
    cublasDaxpy(handle, n, &alpha, k3.ptr, 1, yerr.ptr, 1);
    alpha = h*e4;
    cublasDaxpy(handle, n, &alpha, k4.ptr, 1, yerr.ptr, 1);
    alpha = h*e5;
    cublasDaxpy(handle, n, &alpha, k5.ptr, 1, yerr.ptr, 1);
    alpha = h*e6;
    cublasDaxpy(handle, n, &alpha, k6.ptr, 1, yerr.ptr, 1);
    alpha = h*e7;
    cublasDaxpy(handle, n, &alpha, dydxnew.ptr, 1, yerr.ptr, 1);
}

template <class D>
void StepperDopr5<D>::prepare_dense(const double h) {
    /*
    Wrapper/launcher for calculate_dense
    */
    int BLOCK_SIZE = (n >= 1024) ? 1024 : 32*(1+((n-1)/32));
    dim3 blockDim(BLOCK_SIZE);
    dim3 gridDim(1+(n+1)/BLOCK_SIZE);
    calculate_dense<<<gridDim, blockDim>>>(h, n, y.ptrAt(), yout.ptrAt(),
                                dydx.ptrAt(), dydxnew.ptrAt(), rcont1.ptrAt(),
                                rcont2.ptrAt(), rcont3.ptrAt(), rcont4.ptrAt(),
                                rcont5.ptrAt(), k3.ptrAt(), k4.ptrAt(),
                                k5.ptrAt(), k6.ptrAt());
}

template <typename D>
void StepperDopr5<D>::save_dense(Trajectory &out, const double x, const double h) {
    /*
    Evaluates the solution at an arbitraty point x by using the coefficients
    prepared by prepare_dense.
    */
    double s = (x - xold)/h;
    double s1 = 1.0 - s;
    ytemp = rcont4;
    cublasDaxpy(handle, n, &s1, rcont5.ptrAt(), 1, ytemp.ptr, 1);
    yinterp = rcont3;
    cublasDaxpy(handle, n, &s, ytemp.ptrAt(), 1, yinterp.ptr, 1);
    ytemp = rcont2;
    cublasDaxpy(handle, n, &s1, yinterp.ptrAt(), 1, ytemp.ptr, 1);
    yinterp = rcont1;
    cublasDaxpy(handle, n, &s, ytemp.ptrAt(), 1, yinterp.ptr, 1);

    out.storeSol(x, yinterp);
}


template <class D>
double StepperDopr5<D>::error() {
    double err;
    // calculate sk = yerr/(atol + rtol*max(y, yout))
    int BLOCK_SIZE = (n >= 1024) ? 1024 : 32*(1+((n-1)/32));
    dim3 blockDim(BLOCK_SIZE);
    dim3 gridDim(1+(n+1)/BLOCK_SIZE);
    prepare_sk<<<gridDim, blockDim>>>(n, yerr.ptr, y.ptr, yout.ptr, atol, rtol, sk.ptr);
    // calculate sqrt(sum(sk**2))
    cublasDnrm2(handle, n, sk.ptr, 1, &err);
    // return 1/sqrt(n)*err, that is:
    // sqrt((1/N)*sum((yerr/(atol+rtol*max(y, yout)))**2))
    return oosqrtn*err;
}

template <class D>
StepperDopr5<D>::Controller::Controller() : reject(false), errold(1e-4) {}
// Step size controller for fifth-order Dormand-Prince method.

template <class D>
bool StepperDopr5<D>::Controller::success(const double err, double &h) {
/*
    Returns true if err <= 1, false otherwise. If step was successful, sets hnext
    to the estimated optimal stepsize for the next step. If the step failed,
    reduces h appropriately for another try.
*/
    // Set beta to a nonzero value for PI control. 0.04–0.08 is a good default.
    static const double beta=0.0, alpha=0.2-beta*0.75, safe=0.9, minscale=0.2,
    maxscale=10.0;
    double scale;
    reject = err > 1;
    if (!reject) {
        // Step successfull (yay!). Compute hnext.
        if (err == 0) {
            scale = maxscale;
        } else {
            scale = safe*std::pow(err,-alpha)*std::pow(errold,beta);
            // Ensure scale is within bounds
            if (scale < minscale) scale = minscale;
            else if (scale > maxscale) scale = maxscale;
        }
        // Don’t let step increase if last one was rejected
        if (reject) hnext = h*std::min(scale, 1.0);
        else hnext = h*scale;
        // Bookkeping for next call
        errold = std::max(err, 1e-4);
        reject = false;
    } else {
        // Truncation error too large, reduce stepsize.
        // scale factor for step size = safery*(1/error)**(1/5)
        scale = std::max(safe*std::pow(err, -alpha), minscale);
        h *= scale;
        reject = true;
    }
    // success is the oposite of reject
    return !reject;
}

////////////////////////////////// INTEGRATOR //////////////////////////////////
template<typename Stepper>
class Integrator {
public:
    Integrator(cublasHandle_t &handle, typename Stepper::Dtype &df, double *y_h,
               int n, double atol, double rtol, double h0, double hmin,
               Trajectory &out, double x0 = 0);


    void integrate(double x0, double xf);
    // void integrateToConvergence(double threshold, double x0 = 0);
    void systemToHost(double *y_h, double &t_h);
    void systemToDevice(double *y_h);
protected:
    typename Stepper::Dtype &df;     // Model
    DevVector<double> y, y0, dydx;          // State vector, initial state, derivative
    double x;                        // Independent variable
    int n;                           // State vector lenght
    Stepper stepper;                 // Stepper object
    double h, hmin;                  // Step size
    unsigned long nstp, nok, nbad;   // Step counters
    double atol, rtol;               // Absolute and relative tolerances
    unsigned long MAX_STEP = std::numeric_limits<unsigned long>::max();
    double EPS;                      // Epsilon
    bool dense;                      // true if dense output requested
    cudaError_t cudaState;           // CUDA error codes
    cublasStatus_t cublasState;      // cuBLAS error codes
    cublasHandle_t &handle;          // cuBLAS handler
    Trajectory &out;                 // Output

    // double distanceToConvergence();  // distance to convergence
};

template<class Stepper>
Integrator<Stepper>::Integrator(cublasHandle_t &handle, typename Stepper::Dtype &df,
                                double *y_h, int n, double atol, double rtol,
                                double h0, double hmin, Trajectory &out, double x0) :
    handle(handle), df(df), x(x0), n(n), atol(atol), rtol(rtol), h(h0),
    hmin(hmin), y(n), y0(n), dydx(n), nstp(0), nok(0), nbad(0), out(out),
    stepper(handle, df, y, dydx, x, atol, rtol)
{
    // EPS = minimal representable difference between 1.0 and the smallest
    //       possible value
    EPS = std::numeric_limits<double>::epsilon();
    // Transfer y from host to device (y_d <- y_h)
    y.copyFromHost(y_h, n);
    // Set y0 to starting state
    y0 = y;
    // TODO: add support for non-dense output
    out.initdBuffer();
}

template<class Stepper>
void Integrator<Stepper>::integrate(double x0, double xf) {
    x = x0;
    // sign of h depends on "direction" of x0 with respect to xf
    h = (xf > x0) ? std::abs(h) : (-1)*std::abs(h);
    // Store initial solution
    out.storeSol(x, y);
    // Calculate starting derivative
    df(handle, x, y, dydx);
    // TODO: add an explanatory comment here
    std::cout << "Starting integration.\n";
    
    for (nstp=0; nstp<MAX_STEP; nstp++) {
        if (nstp % 1000 == 0) {
            std::cout << "steps: " << nstp << " time: " << x << std::endl;
        }
        // check if step can overshoot (why multiply by (xf-x0)???)
        if ((x+h*1.0001-xf)*(xf-x0) > 0.0) {
            // reduce it to remaining distance if so
            h = xf-x;
        }
        // Take a step
        stepper.step(h);
        // if taken stepsize is what was expected, increase ok counter
        if (stepper.hdid == h) ++nok; else ++nbad;
        stepper.save_dense(out, x, h);
        // Check if done
        if ((x-xf)*(xf-x0) >= 0.0) {
            // Update y0
            y0 = y;
            // Ensure last step is saved
            out.storeSol(x, y);
            return;  // Normal exit
        }
        // check stepsize is avobe minimum
        if (std::abs(stepper.hnext) <= hmin) {
            // FIXME: is this the right exception?
            throw std::runtime_error("Integrator stepsize too small");
        }
        h = stepper.hnext;
    }
    // if we get here without returning, we took too many steps
    throw std::runtime_error("Too many steps in routine Odeint");
}

template<class Stepper>
void Integrator<Stepper>::systemToHost(double *y_h, double &t_h) {
    cudaState = cudaMemcpy(y_h, y.ptrAt(), y.bitsize, cudaMemcpyDeviceToHost);
    if (cudaState != cudaSuccess) {
        std::cout << "Data transfer (Device->Host) failed";
        exit(EXIT_FAILURE);
    }
    t_h = x;
}

template<class Stepper>
void Integrator<Stepper>::systemToDevice(double *y_h) {
    y.copyFromHost(y_h, n);
}

#endif
