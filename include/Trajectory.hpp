#ifndef _TRAJECTORY_
#define _TRAJECTORY_

#include <string>
#include <memory>
#include <vector>

typedef int TrajectoryMode_t;
const TrajectoryMode_t TrajectoryFromHost = 0;
const TrajectoryMode_t TrajectoryFromDevice = 1;

class Trajectory {
private:
    cudaError_t cudaState;  // cuda error states
    // Return all characters after the last ".", or empty string if no ".".
    std::string getFilenameExtension(std::string filename);
    std::vector<double> splitToDouble(std::string s, const std::string sep);
public:
    int n;  // number (in words) of individual trajectories
    int len;  // length (in words) of individual trajectories
    std::unique_ptr< std::vector<double> > t, data;  // time and data vectors
    
    // Constructor from data stored in host or device memory
    Trajectory(double *t_in, double *data_in, int rows, int cols, TrajectoryMode_t mode);
    //Constructor for empty object
    Trajectory(int cols);
    // Constructor from data in file
    Trajectory(std::string filename);
    Trajectory(const char filename[]);
    
    // append new time and data to the end of the trajectory
    void append(double* t_app, double* data_app, int rows_app, TrajectoryMode_t mode);
    // Print contents to cout
    void print();
    void print(int row, int col = -1);
    // Saves data to file in format especified by filename extension
    void toFile(std::string);
    void toFile(const char filename[]);
};

#endif