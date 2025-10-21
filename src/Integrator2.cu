#include "../include/Integrator.hpp"
#include <iostream>
#include <vector>
#include <cstdio>
#include <cmath>
#include <new>  // bad_alloc exception


__global__ void Ddvv(double *v, const double *w, int n) {
    /*Divides each element of v by its corresponding element of w and stores the
    result in v.
    Divisions by zero are skipped*/
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n  && w[i] != 0) {
        v[i] = v[i]/w[i];
    }
}

__global__ void compv(const double *v, const double *w, bool *result, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) result[i] = (v[i] == w[i]);
}


Integrator::Integrator(cublasHandle_t &handle, Model *f, double *y_h, int n) :
    handle(handle), f(f), n(n), size_y = (n*sizeof(double))
{
    // Allocate device memory for y, y0, dydx and check success
    double *ptrs[3] = {y, yo, dydx};
    for (int i=0 i<3; i++) {
        cudaState = cudaMalloc((void**)&(ptrs[i]), size_y);
            if (cudaState != cudaSuccess) {
            std::cout << "Device memory allocation failed.\n";
            throw std::bad_alloc();
        }
    }
    // Transfer y from host to device (y_d <- y_h)
    cudaState = cudaMemcpy(y, y_h, size_y, cudaMemcpyHostToDevice);
    // Check success
    if(cudaState != cudaSuccess) {
            std::cout << "Data transfer (Host -> Device) failed.\n";
            exit(EXIT_FAILURE);
        }
    // Set y0 to starting state
    cudaMemcpy(y0, y, size_y, cudaMemcpyDeviceToDevice);
}

Integrator::~Integrator() {
    cudaFree(y);
    cudaFree(y0);
    cudaFree(dydx);
}

Trajectory Integrator::integrateTrj(double x0, double t_end, double h, int steps) {
    double *sols;
    double *ders; // DEBUG
    double x = x0;
    int sol_count = 0;
    unsigned long step_count = 0;
    int steps_per_sol = (int)ceil((t_end-t_start)/(h*steps));
    size_t size_sols = (steps+1) * size_y;  // One extra for x=0
    
    
    // Allocate device memory for trajectory
    cudaState = cudaMalloc((double**)&sols, size_sols);
    if (cudaState != cudaSuccess) {
        std::cout << "Failed to allocate device memory";
        throw std::bad_alloc();
    }
    // DEBUG: allocate memory for derivatives
    double *dydx;
    cudaState = cudaMalloc((double**)&dydx, size_y);
    if (cudaState != cudaSuccess) {
        std::cout << "Failed to allocate device memory";
        throw std::bad_alloc();
    }
    cudaState = cudaMalloc((double**)&ders, size_sols);
    if (cudaState != cudaSuccess) {
        std::cout << "Failed to allocate device memory";
        throw std::bad_alloc();
    }
    // Allocate host memory for times
    double *times = new double[steps+1];

    std::cout << "Starting integration." << std::endl;
    
    // DEBUG: store initial derivative
    (*f)(handle, y, dydx, x);
    cudaMemcpy(ders+(n*sol_count), dydx, size_y, cudaMemcpyDeviceToDevice);
    
    // store initial condition
    cudaMemcpy(sols, y, size_y, cudaMemcpyDeviceToDevice);
    times[sol_count] = x;
    sol_count++;
    step_count++;

    // step while not at t_end
    while (x < t_end) {
        step_count++;
        // DEBUG: Store the value of the derivative
        (*f)(handle, y, dydx, x);
        if (step_count % steps_per_sol == 0) {
            cudaState = cudaMemcpy(ders+(n*sol_count), dydx, size_y, cudaMemcpyDeviceToDevice);
        }
        
        step(x, h, y);  // (x, f(x)) -> step -> (x + h, f(x + h))
        x += h;
        if (step_count % steps_per_sol == 0) {
            // Store solution
            cudaState = cudaMemcpy(sols+(n*sol_count), y, size_y, cudaMemcpyDeviceToDevice);
            if (cudaState != cudaSuccess) {
                std::cout << "Integrator: Device -> Device memcpy failed.\n";
                std::cout << "CUDA Error: " << cudaGetErrorString(cudaState) << "\n";
                exit(EXIT_FAILURE);
            }
            times[sol_count] = x;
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
    
    // DEBUG: store derivatives to file
    Trajectory ders_h = Trajectory(times, ders, sol_count, n, TrajectoryFromDevice);
    ders_h.toFile("derivatives.txt");
    
    // Instantiate return object
    Trajectory sol = Trajectory(times, sols, sol_count, n, TrajectoryFromDevice);
    
    //DEBUG: cleanup
    cudaFree(ders);
    cudaFree(dydx);
    
    // Cleanup and return
    cudaFree(sols);
    delete[] times;
    return sol;
}

/*void Integrator::pythagorean(double t_start, double dt, Trajectory &sol_h, double density, double threshold, unsigned long max_steps) {
    // Variables
    double t = t_start;
    unsigned long step_count = 0;
    double *sols;  // Solution storage in device memory
    // steps between each solution
    int steps_per_sol = (int)ceil(1.0/(density*dt));
    int sol_count = 0;
    int steps_per_check = 10000;
    double distance = distanceToConvergence();
    // Kernel launch variables
    int BLOCK_SIZE = (n >= 1024) ? 1024 : 32*(1+((n-1)/32));
    dim3 blockDim(BLOCK_SIZE);
    dim3 gridDim(1+(n+1)/BLOCK_SIZE);
    // Device memory operations
    size_t av_memory;
    size_t total_memory;
    cudaState = cudaMemGetInfo(&av_memory, &total_memory);
    if (cudaState != cudaSuccess) {
        std::cout << "Failed to get available device memory";
        exit(EXIT_FAILURE);
    }
    size_t size_sols = av_memory/100;  // get 1% of memory
    unsigned max_sols = size_sols/(sizeof(double));
    double *times =  new double[max_sols];
    cudaState = cudaMalloc((void**)&sols, size_sols);
    if (cudaState != cudaSuccess) {
        std::cout << "Device memory allocation failed.\n";
        throw std::bad_alloc();
    }
    size_t size_comp = n*sizeof(bool);
    // cup comparators
    bool c;
    vector<bool> *comp_h(n);
    bool *comp_d;
    cudaState = cudaMalloc((void**)&c, size_comp);
    if (cudaState != cudaSuccess) {
        std::cout << "Device memory allocation failed.\n";
        throw std::bad_alloc();
    }
    
    // store initial solution
    cudaMemcpy(sols, &y[n-1], sizeof(double), cudaMemcpyDeviceToDevice);
    times[0] = t;
    sol_count++;

    // Step until convergence criteria is met or max steps are reached
    std::cout << "Starting integration.\n";
    while (distance > threshold && step_count < max_steps) {
        step(t, dt);
        t += dt;
        step_count++;
        
        // check change
        compv<<<gridDim, blockDim>>>(y, dy, comp_d, n);
        cudaState = cudaDeviceSynchronize();
        cudaMemcpy(comp_h.begin(), comp_d, size_comp, cudaMemcpyDeviceToHost);
        for (bool c : comp_h) {
            if (!c) {
                // One is different. Continue integrating.
                break
            }
        }
        // Store solution every steps_per_sol steps
        if (step_count % steps_per_sol == 0) {
            cudaMemcpy(sols + sol_count, &y[n-1], sizeof(double), cudaMemcpyDeviceToDevice);
            times[sol_count] = t;
            sol_count++;
            
            if (sol_count >= max_sols) {
                sol_h.append(times, sols, sol_count, TrajectoryFromDevice);
                sol_count = 0;
            }
        }
        
        // Check convergence every steps_per_check steps
        if (step_count % steps_per_check == 0) {
            distance = distanceToConvergence();
            
            // Adapt steps_per_check to relative distance between to threshold
            float ratio = distance/threshold;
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
        
        if(step_count % 5000 == 0) {
            std::cout << "Distance: " << distance << " time: " << t_start + step_count*dt << "\n";
        }
    }
    // Report criteria for ending integration
    if (distance <= threshold) {
        std::cout << "Converged after " << step_count << " steps.\n Distance: "
        << distance << ".\n";
    } else {
        std::cout << "Failed to converge.\n Distance: " << distance << ".\n";
    }
    // Transfer solutions to host
    sol_h.append(times, sols, sol_count, TrajectoryFromDevice);
    
    // Free memory
    cudaFree(sols);
    cudaFree(comp_d);
    delete[] times;
}*/

void Integrator::integrateToConvergence(double t_start, double h, Trajectory &sol_h, double density, double threshold, unsigned long max_steps) {
    x = t_start;
    unsigned long step_count = 0;
    double *sols;  // Solution storage in device memory
    // steps between each solution
    int steps_per_sol = (int)ceil(1.0/(density*h));
    int sol_count = 0;
    int steps_per_check = 10000;
    double distance = distanceToConvergence();
    size_t av_memory;
    size_t total_memory;
    cudaState = cudaMemGetInfo(&av_memory, &total_memory);
    if (cudaState != cudaSuccess) {
        std::cout << "Failed to get available device memory";
        exit(EXIT_FAILURE);
    }
    size_t size_sols = av_memory/100;  // get 1% of memory
    unsigned max_sols = size_sols/(sizeof(double));
    double *times =  new double[max_sols];
    cudaState = cudaMalloc((void**)&sols, size_sols);
    if (cudaState != cudaSuccess) {
        std::cout << "Device memory allocation failed.\n";
        throw std::bad_alloc();
    }
    // store initial solution
    cudaMemcpy(sols, &y[n-1], sizeof(double), cudaMemcpyDeviceToDevice);
    times[0] = x;
    sol_count++;

    // Step until convergence criteria is met or max steps are reached
    std::cout << "Starting integration.\n";
    while (distance > threshold && step_count < max_steps) {
        step(x, h, y);
        x += h;
        step_count++;
        
        // Store solution every steps_per_sol steps
        if (step_count % steps_per_sol == 0) {
            cudaMemcpy(sols + sol_count, &y[n-1], sizeof(double), cudaMemcpyDeviceToDevice);
            times[sol_count] = x;
            sol_count++;
            
            if (sol_count >= max_sols) {
                sol_h.append(times, sols, sol_count, TrajectoryFromDevice);
                sol_count = 0;
            }
        }
        
        // Check convergence every steps_per_check steps
        if (step_count % steps_per_check == 0) {
            distance = distanceToConvergence();
            
            // Adapt steps_per_check to relative distance between to threshold
            float ratio = distance/threshold;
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
        
        if(step_count % 5000 == 0) {
            std::cout << "Distance: " << distance << " time: " << t_start + step_count*h << "\n";
        }
    }
    // Report criteria for ending integration
    if (distance <= threshold) {
        std::cout << "Converged after " << step_count << " steps.\n Distance: "
        << distance << ".\n";
    } else {
        std::cout << "Failed to converge.\n Distance: " << distance << ".\n";
    }
    // Transfer solutions to host
    sol_h.append(times, sols, sol_count, TrajectoryFromDevice);
    
    // Free memory
    cudaFree(sols);
    delete[] times;
}


void Integrator::systemToHost(double *y_h, double t_h) {
    cudaState = cudaMemcpy(y_h, y, size_y, cudaMemcpyDeviceToHost);
    if (cudaState != cudaSuccess) {
        std::cout << "Data transfer (Device->Host) failed";
        exit(EXIT_FAILURE);
    }
    if (t_h >= 0) {
        x = t_h;
    }
}


void Integrator::systemToDevice(double *y_h) {
    cudaState = cudaMemcpy(y_h, y, size_y, cudaMemcpyHostToDevice);
    if (cudaState != cudaSuccess) {
        std::cout << "Data transfer (Device->Host) failed";
        exit(EXIT_FAILURE);
    }
}

    
void RK4::step(double x, double dt, double *dydx) {
    // set y0 to initial state
    cudaMemcpy(y0, y, size_y, cudaMemcpyDeviceToDevice);
    // calculate k1 and store on k
    (*f)(handle, y0, k, x);
    double coef[] = {1, 2, 2, 1};
    double alpha = dt/6;
    // dy <- dt/6  * k1 + dy
    cublasDaxpy(handle, n, &alpha, k, 1, dydx, 1);
    
    // calculate k2-k4 and add weighted to y
    for (int i=1; i<4; i++) {
        // b <- y0
        cudaMemcpy(b, y0, size_y, cudaMemcpyDeviceToDevice);
        alpha = dt/coef[i];
        // b <- dt/coef[i]*k + y0
        cublasDaxpy(handle, n, &alpha, k, 1, b, 1);
        // f(dt/coef[i]*k + y0) = ki
        (*f)(handle, b, k, x);  
        alpha = (dt/6)*coef[i];
        // dy <- (dt/6)*coef[i] * k + dy
        cublasDaxpy(handle, n, &alpha, k, 1, dydx, 1);
    }
}

/*double RK4::step(double t) {
    double dt;
    int imax;
    double dymax;
    double dtmax = 0.5;
    // set y0 to initial state
    cudaMemcpy(y0, y, size_y, cudaMemcpyDeviceToDevice);
    // calculate k1 and store on k
    (*f)(handle, y0, k, t);
    double coef[] = {1, 2, 2, 1};
    double alpha = dt/6;
    // y <- dt/6  * k1 + y (where y=y0)
    cublasDaxpy(handle, n, &alpha, k, 1, y, 1);  // afterwards, y != y0
    // find max derivative
    cublasIdamax(handle, n, k, 1, &imax);
    --imax;  // Be careful with 1-based index
    cudaState = cudaMemcpy(&dymax, k + imax, sizeof(double), cudaMemcpyDeviceToHost);
    if (cudaState != cudaSuccess) {
        std::cout << "Data transfer (Device->Host) failed\n";
        std::cout << cudaGetErrorString(cudaState) << "\n";
    }
    // Calculate dt
    dt = 1e-3/std::abs(dymax)
    // Do not step over dtmax
    if (dt > dtmax) dt = dtmax;
    // calculate k2-k4 and add weighted to y
    for (int i=1; i<4; i++) {
        // b <- y0
        cudaMemcpy(b, y0, size_y, cudaMemcpyDeviceToDevice);
        alpha = dt/coef[i];
        // b <- dt/coef[i]*k + y0
        cublasDaxpy(handle, n, &alpha, k, 1, b, 1);
        // f(dt/coef[i]*k + y0) = ki
        (*f)(handle, b, k, t);  
        alpha = (dt/6)*coef[i];
        // y <- (dt/6)*coef[i] * ki + y
        cublasDaxpy(handle, n, &alpha, k, 1, y, 1);
    }
    return dt;
}*/

RK4::RK4(cublasHandle_t &handle, Model *f, double *y_h, int n)
: Integrator(handle, f, y_h, n)
{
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
    
RK4::~RK4() {
    cudaFree(y0);
    cudaFree(k);
    cudaFree(b);
}

double RK4::distanceToConvergence() {
    double norm;
    // Store derivative in k
    (*f)(handle, y, k, x);
    // Calculate norm
    cublasDnrm2(handle, n, k, 1, &norm);
    return norm;
}

RK4strict::RK4strict(cublasHandle_t &handle, Model *f, double *y_h, int n)
: RK4(handle, f, y_h, n) { }

double RK4strict::distanceToConvergence() {
    int imax;  // stores the index of the max element
    double norm;  // "absolute" norm
    double rNorm;  // "relative" norm
    // Store derivative of state (dy) in k
    (*f)(handle, y, k, x);
    // Store infinite norm
    cublasIdamax(handle, n, k, 1, &imax);
    --imax; // Goddamn 1-based index
    cudaState = cudaMemcpy(&norm, k + imax, sizeof(double), cudaMemcpyDeviceToHost);
    if (cudaState != cudaSuccess) {
        std::cout << "Data transfer (Device->Host) failed\n";
        std::cout << cudaGetErrorString(cudaState) << "\n";
    }
    // Normalize dy dividing element-by-element by y
    // TODO: Is this grid calculation ok?
    int BLOCK_SIZE = (n >= 1024) ? 1024 : 32*(1+((n-1)/32));
    dim3 blockDim(BLOCK_SIZE);
    dim3 gridDim(1+(n+1)/BLOCK_SIZE);
    Ddvv<<<gridDim, blockDim>>>(k, y, n);
    cudaState = cudaDeviceSynchronize();
    if (cudaState != cudaSuccess) {
        std::cout << "Vector division failed\n";
        std::cout << cudaGetErrorString(cudaState) << "\n";
    }
    // Store infinite relative norm
    cublasState = cublasIdamax(handle, n, k, 1, &imax);
    --imax; // Goddamn 1-based index
    cudaState = cudaMemcpy(&rNorm, k + imax, sizeof(double), cudaMemcpyDeviceToHost);
    if (cudaState != cudaSuccess) {
        std::cout << "Data transfer (Device->Host) failed\n";
        std::cout << cudaGetErrorString(cudaState) << "\n";
    }
    // return max(norm, rNorm)
    norm = std::abs(norm);
    rNorm = std::abs(rNorm);
    return (norm > rNorm) ? norm : rNorm;
}
