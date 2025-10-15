#include "../include/Integrator.hpp"
#include <iostream>
#include <cstdio>
#include <cmath>

#define IDX2C(i,j,ld) (((j)*(ld))+(i))




class Model {
private:
    double a;
    int n;
    double target;
public:
    Model(double a, int n, double target): a(a), n(n), target(target) {}
    void operator() (cublasHandle_t &handle, double *y, double *dy, double /*t*/) {
        cudaMemset((void**)&dy, 0, n*sizeof(double));
        cublasDaxpy(handle, n, &a, y, 1, dy, 1);
    }
    double distThreshold(cublasHandle_t &handle, double *y) {
        int i;
        double ymax;
        cublasIdamax(handle, n, y, 1, &i);
        cudaMemcpy(&ymax, y + i, sizeof(double), cudaMemcpyDeviceToHost);
        return target-ymax;
    }
};


double calcNorm(cublasHandle_t &handle, double* y, double *dy, int n, Model *f) {
    double norm;
    (*f)(handle, y, dy, 0);
    cublasDnrm2(handle, n, dy, 1, &norm);
    return norm;
}


Integrator::Integrator(cublasHandle_t &handle, Model *f, double *y_h, int n){    
    // TODO: Rewrite as template mayhaps
    this->f = f;
    this->n = n;
    
    // CUBLAS handle
    this->handle = handle;
    size_y = n * sizeof(double);
    
    // Allocate device memory for y
    cudaState = cudaMalloc((double**)&y, size_y);
    // Check success
    if(cudaState != cudaSuccess) {
        std::cout << "Device memory allocation failed.\n";
        exit(EXIT_FAILURE);
    }
    // Transfer y from host to device (y_d <- y_h)
    cudaState = cudaMemcpy(y, y_h, size_y, cudaMemcpyHostToDevice);
    // Check success
    if(cudaState != cudaSuccess) {
            std::cout << "Data transfer (Host -> Device) failed.\n";
            exit(EXIT_FAILURE);
        }
    // Allocate device memory for y0
    cudaState = cudaMalloc((double**)&y0, size_y);
    // Check success
    if(cudaState != cudaSuccess) {
        std::cout << "Device memory allocation failed.\n";
        exit(EXIT_FAILURE);
    }
    // Allocate device memory for k
    cudaState = cudaMalloc((double**)&k, size_y);
    // Check success
    if(cudaState != cudaSuccess) {
        std::cout << "Device memory allocation failed.";
        cudaFree(y0);
        exit(EXIT_FAILURE);
    }
    // Allocate device memory for b
    cudaState = cudaMalloc((double**)&b, size_y);
    // Check success
    if(cudaState != cudaSuccess) {
        std::cout << "Device memory allocation failed.";
        cudaFree(y0);
        cudaFree(k);
        exit(EXIT_FAILURE);
    }
    // Syncronize and check for any errors
    cudaState = cudaDeviceSynchronize();
    if (cudaState != cudaSuccess) {
        std::cout << "CUDA Error: " << cudaGetErrorString(cudaState);
        cudaFree(y0);
        cudaFree(k);
        cudaFree(b);
        exit(EXIT_FAILURE);
    }
    
}


// destructor
Integrator::~Integrator() {
    cudaFree(y);
    cudaFree(y0);
    cudaFree(k);
}


void Integrator::rk4(double t, double dt) {
    // set y0 to initial state
    cudaMemcpy(y0, y, size_y, cudaMemcpyDeviceToDevice);
    // calculate k1 and store on k
    (*f)(handle, y0, k, t);
    double coef[] = {1, 2, 2, 1};
    double alpha = dt/6;
    // y <- dt/6  * k1 + y (where y=y0)
    cublasDaxpy(handle, n, &alpha, k, 1, y, 1);  // afterwards, y != y0
    
    // calculate k1-k3 and add weighted to y
    for (int i=1; i<4; i++) {
        // b <- y0
        cudaMemcpy(b, y0, size_y, cudaMemcpyDeviceToDevice);
        alpha = dt/coef[i];
        // b <- dt/coef[i]*k + y0
        cublasDaxpy(handle, n, &alpha, k, 1, b, 1);
        // f(dt/coef[i]*k + y0) = ki
        (*f)(handle, b, k, t);  
        alpha = (dt/6)*coef[i];
        // y <- (dt/6)*coef[i] * k + y
        cublasDaxpy(handle, n, &alpha, k, 1, y, 1);
    }
}


Trajectory Integrator::integrateTrj(double t_start, double t_end, double dt, int steps) {
    double *sols;
    double t = t_start;
    int sol_count = 0;
    unsigned long step_count = 0;
    int steps_per_sol = (int)ceil((t_end-t_start)/(dt*steps));
    size_t size_sols = (steps+1) * size_y;  // One extra for t=0
    
    
    // Allocate device memory for trajectory
    cudaMalloc((double**)&sols, size_sols);
    // Allocate host memory for times
    double *times = new double[steps+1];
    
    std::cout << "Starting integration." << std::endl;
    
    //store initial condition
    cudaMemcpy(sols, y, size_y, cudaMemcpyDeviceToDevice);
    times[sol_count] = t;
    sol_count++;
    step_count++;
    
    // step while not at t_end
    while (t < t_end) {  
        rk4(t, dt);  // (t, f(t)) -> step -> (t + dt, f(t + dt))
        step_count++;
        t += dt;
        if (step_count % steps_per_sol == 0) {
            // Store solution
            cudaState = cudaMemcpy(sols+(n*sol_count), y, size_y, cudaMemcpyDeviceToDevice);
            if (cudaState != cudaSuccess) {
                std::cout << "Integrator: Device -> Device memcpy failed.\n";
                std::cout << "CUDA Error: " << cudaGetErrorString(cudaState) << "\n";
                exit(-1);
            }
            times[sol_count] = t;
            sol_count++;
        }
    }
    if(sol_count > steps+1) {  // TODO: remove debug
        std::cout << "Interpolator stored too many steps.\n";
    }
    // Syncronize and check for any errors
    cudaState = cudaDeviceSynchronize();
    if (cudaState != cudaSuccess) {
        std::cout << "CUDA Error: " << cudaGetErrorString(cudaState);
        exit(EXIT_FAILURE);
    }
    
    std::cout << "Finished integration." << std::endl;
    
    // Instantiate return object
    Trajectory sol = Trajectory(times, sols, sol_count, n, TrajectoryFromDevice);
    
    // Cleanup and return
    cudaFree(sols);
    delete times;
    return sol;
}


void Integrator::integrateToConvergence(double dt, Trajectory &sol_h, double density,
                                        double threshold, std::function<double(cublasHandle_t, const double*)> convergenceDistance,
                                        unsigned long max_steps) {
    double *sols;
    double t = t_start;
    unsigned long step_count = 0;
    int steps_per_sol = (int)ceil(1.0/(density*dt));
    int sol_count = 0;
    int steps_per_check = 10000;
    
    // Check available memory
    size_t av_memory;
    size_t total_memory;
    double distance = convergenceDistance(handle, y);
    cudaState = cudaMemGetInfo(&av_memory, &total_memory);
    if (cudaState != cudaSuccess) {
        std::cout << "Failed to check device memory";
        exit(-1);
    }
    
    // Request 1% of available memory to store trajectory
    size_t size_sols = av_memory/100;
    unsigned max_sols = size_sols/sizeof(double);
    
    // Allocate space for trajectory
    double *times =  new double[max_sols];
    cudaState = cudaMalloc((void**)&sols, size_sols);
    if (cudaState != cudaSuccess) {
        std::cout << "Device memory allocation failed.\n";
        exit(-1);
    }
    
    // store initial solution
    cudaMemcpy(sols, &y[n-1], sizeof(double), cudaMemcpyDeviceToDevice);
    times[0] = t;
    sol_count++;
    
    // Step until convergence criteria is met or max steps are reached
    std::cout << "Starting integration.\n";
    while (distance > threshold && step_count < max_steps) {
        rk4(t, dt);
        t += dt;
        step_count++;
        
        // Store solution every steps_per_sol steps
        if (step_count % steps_per_sol == 0) {
            cudaMemcpy(sols + sol_count, &y[n-1], sizeof(double), cudaMemcpyDeviceToDevice);
            times[sol_count] = t;
            sol_count++;
            
            // Send solution pack to host if available memory runs out
            if (sol_count >= max_sols) {
                sol_h.append(times, sols, sol_count, TrajectoryFromDevice);
                sol_count = 0;
            }
        }
        
        // Check convergence distance every steps_per_check steps
        if (step_count % steps_per_check == 0) {
            distance = convergenceDistance(handle, y);
            
            // Adapt steps_per_check to relative distance to threshold
            double ratio = distance/threshold;
            if (ratio > 1000) {
                steps_per_check = 10000;
            } else if (ratio > 10) {
                steps_per_check = 1000;
            } else if (ratio > 2) {
                steps_per_check = 200;
            } else {
                steps_per_check = 20;
            }
        }
        
        if (step_count % 5000 == 0) {
            std::cout << "Distance: " << distance << " time: " << step_count*dt << "\n";
        }
    }
    // Report criteria for ending integration
    if (distance <= threshold) {
        std::cout << "Converged after " << step_count << " steps.\n Distance: " << 
        distance << ".\n";
    } else {
        std::cout << "Failed to converge after " << step_count <<
        " steps.\n Distance: " << distance << ".\n";
    }
    // Transfer solutions to host
    sol_h.append(times, sols, sol_count, TrajectoryFromDevice);
    
    // Free memory
    cudaFree(sols);
    delete[] times;
}


/*void Integrator::integrateToConvergence(double dt, Trajectory &sol_h, double density, double threshold, unsigned long max_steps) {
    using namespace std::placeholders;  // for _1, _2, _3...
    double *dy = new double[n];
    std::function<double(cublasHandle_t, const double*)> checkNorm = std::bind(calcNorm, _1, _2, dy, n, f);
    integrateToConvergence(dt, sol_h, density, threshold, checkNorm, max_steps);
    delete[] dy;
}*/


void Integrator::updateSystem(double *y_h) {
    // Copy system state to host vector
    cudaState = cudaMemcpy(y_h, y, size_y, cudaMemcpyDeviceToHost);
    // Check success
    if (cudaState != cudaSuccess) {
        std::cout << "Data transfer (device->host) failed.";
        exit(EXIT_FAILURE);
    }
}

void Integrator::resetSystem(double *y_h) {
    // Copy system state from host vector
    cudaState = cudaMemcpy(y, y_h, size_y, cudaMemcpyHostToDevice);
    // Check success
    if (cudaState != cudaSuccess) {
        std::cout << "Data transfer (host->device) failed.";
        exit(EXIT_FAILURE);
    }
}

int main(){
    using namespace std::placeholders;  // for _1, _2, _3...
    cublasHandle_t handle;
    cublasCreate(&handle);
    
    int N = 5;
    double y_h[N] = {0, 0.1, 0.5, 1, 2};
    double dt = 1e-3;
    double density = 20;
    double threshold = 0;
    Model toymodel(2.0, N, 2e10);
    std::function<double(cublasHandle_t, const double*)> distance = std::bind(&Model::distThreshold, &toymodel, _1, _2);
    
    Integrator integrator(handle, &toymodel, y_h, N);
    Trajectory sol(1);
    integrator.integrateToConvergence(dt, sol, density, threshold, distance);
    
    sol.toFile("ToySystemSol");
    
    cublasDestroy(handle);
}