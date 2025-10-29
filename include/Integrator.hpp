#ifndef _INTEGRATOR_
#define _INTEGRATOR_

#include "Steppers.hpp"
#include <algorithm>

// Forward declarations
void __global__ Ddvv(double*, const double*, int);
void __global__ compv(const double*, const double*, bool*, int);
void __host__ printDV(const DevVector<double> &);
void __global__ fillCup(double*, double*, double*, int, double, double);


class PythagoreanCup {
public:
    PythagoreanCup(DevVector<double> &y, DevVector<double> &dydx, int n) :
        n(n), y(y), dydx(dydx), cup(n) {}
    void operator()(double h);
private:
    const double EPS = std::numeric_limits<double>::epsilon();
    int n;
    DevVector<double> &y, &dydx;
    DevVector<double> cup;
};


template<typename Stepper>
class Integrator {
    /*
    Integrator with adaptative step size.
    Calls Stepper, who is responsible for changing stepsize.
    */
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
    DevVector<double> y, y0, dydx;   // State vector, initial state, derivative
    double x;                        // Independent variable
    int n;                           // State vector lenght
    Stepper stepper;                 // Stepper object
    PythagoreanCup cup;              // Pythagorean cup
    double h, hmin;                  // Step size
    unsigned long nstp, nok, nbad;   // Step counters
    double atol, rtol;               // Absolute and relative tolerances
    const unsigned long MAX_STEP = std::numeric_limits<unsigned long>::max();
    const double EPS = std::numeric_limits<double>::epsilon();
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
    stepper(handle, df, y, dydx, x, atol, rtol), cup(y, dydx, n)
{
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
            // <DEBUG>
            // char a;
            // std::cout << "DEBUG: pausing for user...";
            // std::cin >> a;
            // </DEBUG>
        }
        // check if step can overshoot (why multiply by (xf-x0)???)
        if ((x+h*1.0001-xf)*(xf-x0) > 0.0) {
            // reduce it to remaining distance if so
            h = xf-x;
        }
        // Take a step
        stepper.step(h);
        // Check for cup
        cup(stepper.hdid);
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
