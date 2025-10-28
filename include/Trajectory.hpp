#ifndef _TRAJECTORY_
#define _TRAJECTORY_

#include <string>
#include <vector>
#include <memory>
#include "../include/DevVector.hpp"


typedef int TrajectoryMode_t;
const TrajectoryMode_t TrajectoryFromHost = 0;
const TrajectoryMode_t TrajectoryFromDevice = 1;

class Trajectory {
private:
    cudaError_t cudaState;  // cuda error states
    // Return all characters after the last ".", or empty string if no ".".
    std::string getFilenameExtension(std::string filename);
    std::vector<double> splitToDouble(std::string s, const std::string sep);
    std::unique_ptr<DevVector<double> > dBuffer;
    std::vector<double> xtemp;  // Stores x information to be shipped with dBuffer
    bool dBufferIsInit = false;
    unsigned sols = 0;
    unsigned max_sols;  // maximum ammount of solutions to be stored in dBuffer
    std::vector<int> selection;
    
public:
    int nvar;  // number (in words) of input trajectories
    int nstored;  // number (in words) of stored trajectories
    int len;  // length (in words) of stored trajectories
    std::vector<double> x, data;  // time and data vectors
    
    // Constructor from data stored in host or device memory
    Trajectory(double *x_in, double *data_in, int rows, int cols,
               TrajectoryMode_t mode, std::vector<int> selection = std::vector<int>());
    //Constructor for empty object
    Trajectory(int cols, std::vector<int> selection = std::vector<int>());
    // Constructor from data in file
    Trajectory(std::string filename);
    Trajectory(const char filename[]);
    
    ~Trajectory();
    
    // Init device buffer
    void initdBuffer(float fraction = 0.01);
    // Store a single solution
    void storeSol(double x_in, DevVector<double> &data_in);
    // Ship solutions
    void ship();
    // append new time and data to the end of the trajectory
    void append(double* x_app, double* data_app, int rows_app, TrajectoryMode_t mode);
    void append(std::vector<double> x_app, double* data_app, int rows_app, TrajectoryMode_t mode);
    // Print contents to cout
    void print();
    void print(int row, int col = -1);
    // Saves data to file in format especified by filename extension
    void toFile(std::string);
    void toFile(const char filename[]);
};

#endif