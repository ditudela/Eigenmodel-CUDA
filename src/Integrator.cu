#include "../include/Integrator.hpp"
#include <iostream>
#include <cstdio>
#include <cmath>

#define IDX2C(i,j,ld) (((j)*(ld))+(i))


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


void Integrator::integrateToConvergence(double dt, Trajectory &sol_h, double density, double threshold, unsigned long max_steps) {
    double *sols;
    double t = t_start;
    unsigned long step_count = 0;  // necesario?
    int steps_per_sol = (int)ceil(1.0/(density*dt));
    int sol_count = 0;
    int steps_per_norm = 10000;
    double *dy;
    double norm;
    size_t av_memory;
    size_t total_memory;
    cudaState = cudaMemGetInfo(&av_memory, &total_memory);
    if (cudaState != cudaSuccess) {
        std::cout << "Failed to get available device memory";
        exit(-1);
    }
    unsigned max_sols = av_memory/(100*sizeof(double));
    
    // FIXME SPAGHETTI!!
    double prev_norm;
    bool can_converge = false;
    int wait_steps = 0;
    
    double *times =  new double[max_sols];  // FIXME
    cudaState = cudaMalloc((void**)&sols, av_memory/10);
    if (cudaState != cudaSuccess) {
        std::cout << "Device memory allocation failed.\n";
        exit(-1);
    }
    cudaState = cudaMalloc((void**)&dy, size_y);
    if (cudaState != cudaSuccess) {
        std::cout << "Device memory allocation failed.\n";
        exit(-1);
    }
    
    // store initial solution
    cudaMemcpy(sols, &y[n-1], sizeof(double), cudaMemcpyDeviceToDevice);
    times[0] = t;
    sol_count++;

    // calculate starting norm
    (*f)(handle, y, dy, t);
    cublasDnrm2(handle, n, dy, 1, &norm);
    // Step until convergence criteria is met or max steps are reached
    std::cout << "Starting integration.\n";
    while ((!can_converge || wait_steps > 0 || norm > threshold) && step_count < max_steps) {
        rk4(t, dt);
        t += dt;
        step_count++;
        if (wait_steps > 0) wait_steps--;
        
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
        
        // Calculate norm every steps_per_norm steps
        if (step_count % steps_per_norm == 0) {
            (*f)(handle, y, dy, t);
            prev_norm = norm;
            cublasDnrm2(handle, n, dy, 1, &norm);
            // FIXME SPAGHETTI!!
            if (!can_converge) {
                can_converge = prev_norm < norm - 0.01;
                // Esperar 5 unidades de tiempo para volver a comprobar convergencia
                if (can_converge) {
                    wait_steps = (int)(20./dt);
                }   
            }
            // Adapt steps_per_norm to relative distance between norm and threshold
            float ratio = norm/threshold;
            if (ratio < 1000) {
                steps_per_norm = 10000;
            } else if (ratio > 10) {
                steps_per_norm = 1000;
            } else if (ratio > 2) {
                steps_per_norm = 200;
            } else {
                steps_per_norm = 20;
            }
        }
        
        if(step_count % 5000 == 0) {
            std::cout << "Norm: " << norm << " time: " << step_count*dt 
            << " Convergence possible: " << can_converge << "\n";
        }
    }
    // Report criteria for ending integration
    if (norm <= threshold) {
        std::cout << "Converged after " << step_count << " steps.\n Norm: " << 
        norm << ".\n";
    } else {
        std::cout << "Failed to converge.\n Norm: " << norm << ".\n";
    }
    // Transfer solutions to host
    sol_h.append(times, sols, sol_count, TrajectoryFromDevice);
    
    // Free memory
    cudaFree(sols);
    cudaFree(dy);
    delete[] times;
}


void Integrator::updateSystem(double *y_h) {
    // Copy system state to host vector
    cudaState = cudaMemcpy(y_h, y, size_y, cudaMemcpyDeviceToHost);
    // Check success
    if (cudaState != cudaSuccess) {
        std::cout << "Data transfer (device->host) failed";
        exit(EXIT_FAILURE);
    }
}