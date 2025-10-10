#include "../include/Integrator.hpp"
#include "../include/Model.hpp"
#include <iostream>
#include <cstdio>
#include <fstream>
#include <cmath>

#define IDX2C(i,j,ld) (((j)*(ld))+(i))

Trajectory::Trajectory(double *t_in, double *data_in, int rows, int cols, TrajectoryMode_t mode) {
    this->n = cols;
    this->len = rows;
    this->size_time = len * sizeof(double);
    this->size_data = n * size_time;
    this->t = new double[len];
    this->data = new double[len * n];
    if (!t || !data) {
        std::cout << "Host memory allocation failed.\n";
        exit(-1);
    }
    // Transfer data from device
    if (mode == TrajectoryFromDevice) {
        // t is expected to be within host memory regardless of mode
        cudaError_t cudaState;
        cudaState = cudaMemcpy(data, data_in, size_data, cudaMemcpyDeviceToHost);
        // Check success
        if (cudaState != cudaSuccess) {
            std::cout <<  "Data transfer (device->host) failed.\n";
            exit(-1);
        }
        memcpy(t, t_in, size_time);
    }
    else if (mode == TrajectoryFromHost) {
        memcpy(data, data_in, size_data);
        memcpy(t, t_in, size_time);
    }
}

Trajectory::Trajectory(int cols) {
    this->n = cols;
    this->len = 0;
    
}


// Constructor for filename calls
// TODO: implement
Trajectory::Trajectory(std::string filename) {
    std::cout << "TODO: Implement file read method. Exiting.";
    exit(EXIT_FAILURE);
    std::string extension = getFilenameExtension(filename);
    if (extension == "csv" || extension == "txt") {
        0;
    }
}


// constructor for filename string literal calls
Trajectory::Trajectory(const char filename[])
    : Trajectory::Trajectory(std::to_string(filename)) {}


Trajectory::~Trajectory() {
    delete t;
    delete data;
}


void Trajectory::append(double* t_app, double* data_app, int len_app, TrajectoryMode_t mode) {
    double *new_buffer = realloc(data, n*(len+len_app)*sizeof(double));
    if (new_buffer) {
        data = new_buffer;
        len += len_app;
        size_time += len_app*sizeof(double);
        size_data += n*len_app*sizeof(double);
    } else {
        std::cout << "Trajectory memory reallocation failed.\n";
        toFile("last_trajectory.txt");
        throw bad_alloc();
    }
    
}


std::string Trajectory::getFilenameExtension(std::string filename) {
    int i;
    for (i = filename.length()-1; i>=0; --i){
        if (filename[i] == '.') {
            break;
        }
    }
    if (i == -1) return std::string();  // "No-break" condition
    return filename.substr(i+1, filename.length()-i-1);
}

// Class method for storing trajectory to file
void Trajectory::toFile(std::string filename) {
    std::string extension = getFilenameExtension(filename);
    if (extension == "csv" || extension == "txt") {
        // Generate write stream object
        std::cout << "Storing " << filename << ".\n";
        std::ofstream file(filename);
        // String formatter
        char number[15];
        // Column separator = "," for csv or "\t" for txt
        std::string sep = (extension == "csv") ? "," : "\t";
        for (int i=0; i<len; i++) {
            // Write row i
            sprintf(number, "%8.6e", t[i]);
            file << number << sep;
            int j;
            for (j=0; j<n-1; j++) {  // skip last to avoid hanguing separator
                sprintf(number, "%8.6e", data[i*n + j]);
                file << number << sep;
            }
            sprintf(number, "%8.6e", data[i*n + j]);
            file << number << "\n";  // newline after last element
        }
    } else if (extension == "bin" || extension.empty()) {
        std::cout << "TODO: implement support for binary files\n";
        std::cout << "WARNING: "<< filename << " was not written.\n";
    } else {
        std::cout << "WARNING: invalid filename.\n";
        std::cout << "WARNING: "<< filename << " was not written.\n";
    }
}


void Trajectory::toFile(const char filename[]) {
    toFile(std::to_string(filename));
}


// Class method for printing trajectory to console
void Trajectory::print() {
    // Print header
    printf("time\t");
    for (int j=0; j<n; j++) {
                printf("%d\t", j);
            }
    printf("\n");
    // Print time and data
    for (int i=0; i<len; i++) {
            // print row i time
            printf("%8.6e\t", t[i]);
            // print row i data
            int j;
            for (j=0; j<n-1; j++) {  // skip last to avoid hanguing separator
                printf("%8.6e\t", data[i*n + j]);
            }
            printf("%8.6e\n", data[i*n + j]);  // newline after last element
        }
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
    Trajectory sol(times, sols, sol_count, n, TrajectoryFromDevice);
    
    // Cleanup and return
    cudaFree(sols);
    delete times;
    return sol;
}


void Integrator::integrateToConvergence(double dt, Trajectory sol_h, double density, int max_steps, double threshold) {
    double *sols;
    double *times;
    double t = t_start;
    unsigned long step_count;  // necesario?
    int steps_per_sol = (int)ceil(1/(density*dt));
    int sol_count = 0;
    int max_sols = ;
    int steps_per_norm = 1000;
    double *dy;
    double norm;
    cudaState = cudaMalloc((void**)&dy, size_y);
    if (cudaState != cudaSuccess) {
        std::cout << "Device memory allocation failed.\n";
        exit(-1);
    }
    
    
    
    // calculate starting norm
    (*f)(handle, y, dy, t);
    cublasDnrm2(handle, n, dy, 1, &norm);
    // TODO: cada cuántos pasos comprobamos la norma?
    while (norm > threshold) {
        if (max_steps > 0 && step_count >= max_steps) {
            break;
            std::cout << "Failed to converge after " << step_count <<
            " steps.\n Norm: " << norm << ".\n";
        }
        rk4(t, dt);
        t += dt;
        
        if (step_count % steps_per_norm == 0) {
            cudaMemcpy(sols, y, size_y, cudaMemcpyDeviceToDevice);
            times[sol_count] = t;
            sol_count++;
            // sol.append(t, sols, sol_count, TrajectoryFromDevice)
        }
        
        // Calculate norm every steps_per_norm steps
        if (step_count % steps_per_norm == 0) {
            (*f)(handle, y, dy, t);
            cublasDnrm2(handle, n, dy, 1, &norm);
            
            // Adapt steps_per_norm to relative distance between norm and threshold
            if (norm/threshold > 100) {
                steps_per_norm = 1000;
                std::cout << "Norm: " << norm << "\n";
            } else if (norm/threshold > 10) {
                steps_per_norm = 100;
            } else {
                steps_per_norm = 20;
            }
        }
    }
    // No-break condition
    if (norm <= threshold) {
        cout << "Converged after " << step_count << " steps.\n Norm: " << norm
        << ".\n";
    }
}


void Integrator::update_system(double *y_h) {
    // Copy system state to host vector
    cudaState = cudaMemcpy(y_h, y, size_y, cudaMemcpyDeviceToHost);
    // Check success
    if (cudaState != cudaSuccess) {
        std::cout << "Data transfer (device->host) failed";
        exit(EXIT_FAILURE);
    }
}