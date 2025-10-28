#include "../include/Trajectory.hpp"
#include <iostream>
#include <cstdio>
#include <fstream>
#include <cmath>
#include <stdexcept>

void __host__ printDV(const DevVector<double> &);

Trajectory::Trajectory(double *x_in, double *data_in, int rows, int cols,
                       TrajectoryMode_t mode, std::vector<int> selection) :
    nstored(cols), nvar(cols), len(rows), dBufferIsInit(false),
    // initialize empty vectors
    x(std::vector<double>()),
    data(std::vector<double>()),
    selection(selection)
{
    x.insert(x.begin(), x_in, x_in + rows);

    if(mode == TrajectoryFromDevice) {
        data.resize(nstored*rows);
        cudaState = cudaMemcpy(&data[0], data_in, nstored*rows*sizeof(double), cudaMemcpyDeviceToHost);
        if (cudaState != cudaSuccess) {
        std::cout <<  "Data transfer (device->host) failed.\n";
        exit(-1);
        }
    } else if (mode == TrajectoryFromHost) {
        data.insert(data.begin(), data_in, data_in + nstored*rows);
    }

}

// Empty trajectory constructor
Trajectory::Trajectory(int cols, std::vector<int> selection) :
    len(0), dBufferIsInit(false),
    x(std::vector<double>()),
    data(std::vector<double>()),
    selection(selection)
{
    nvar = cols;
    nstored = (selection.empty()) ? cols : selection.size();
}


// Constructor for filename calls
Trajectory::Trajectory(std::string filename) :
    // initialize empty vectors
    x(std::vector<double>()),
    data(std::vector<double>())
{
    std::string extension = getFilenameExtension(filename);
    if (extension == "csv" || extension == "txt") {
        std::string sep = (extension == "csv") ? "," : "\t";
        std::ifstream file(filename);
        if (!file.is_open()) {
            std::cout << "Could not open " << filename << "\n";
            exit(-1);
        }
        std::string line;
        double num;
        size_t pos = 0;
        std::vector<double> numbers;
        bool firstIt = true;
        while(std::getline(file, line)) {
            // Get time
            pos = line.find(sep);
            num = std::stod(line.substr(0, pos));
            x.push_back(num);
            line.erase(0, pos + sep.length());
            // Split the rest
            numbers = splitToDouble(line, sep);
            // Append numbers to data
            data.insert(data.end(), numbers.begin(), numbers.end());
            if(firstIt) {
                nstored = data.size();
                firstIt = false;
            }
        }
        len = x.size();
    }
}


// constructor for filename string literal calls
Trajectory::Trajectory(const char filename[])
    : Trajectory::Trajectory(std::string(filename)) {}


// Default destructor
Trajectory::~Trajectory() = default;


void Trajectory::initdBuffer(float fraction) {
    size_t av_memory;
    size_t total_memory;
    // Check available memory
    cudaState = cudaMemGetInfo(&av_memory, &total_memory);
    if (cudaState != cudaSuccess) {
        std::cout << "Failed to get available device memory";
        exit(EXIT_FAILURE);
    }
    // calculate 1% of available memory
    size_t size_sols = (int)(av_memory*fraction);
    
    max_sols = size_sols/(sizeof(double)*nstored);
    // Check at least one solution fits into assigned memory
    if (nstored*sizeof(double) >=  size_sols) {
        std::string e = "Assigned memory (" + std::to_string(size_sols/8192) +
                        " KB) cannot contain a solution. Try increasing it.";
        throw std::runtime_error(e);
    }
    // Initiate device buffer
    dBuffer = std::make_unique<DevVector<double> >(max_sols*nstored*sizeof(double));
    sols = 0;
    dBufferIsInit = true;
}


void Trajectory::storeSol(double x_in, DevVector<double> &data_in) {
    // Check dBuffer has been initiated
    if (!dBufferIsInit) {
        throw std::logic_error("Device Buffer is uninitialized (Did you call initdBuffer?)");
    }

    // DEBUG
    // printDV(data_in);

    size_t av_space = dBuffer->bitsize - nstored*sols*sizeof(double);
    // Ship solution if there is not enough space
    if (av_space < nstored*sizeof(double)) {
        ship();
    }
    if (selection.empty()) {
        cudaMemcpy(dBuffer->ptrAt(nvar*sols), data_in.ptr, data_in.bitsize, cudaMemcpyDeviceToDevice);
    } else {
        for (int i=0; i<selection.size(); i++) {
            int pos = selection.at(i);
            pos = (pos < 0) ? nvar+pos : pos;
            cudaMemcpy(dBuffer->ptrAt(nvar*sols+i), data_in.ptrAt(pos), sizeof(double), cudaMemcpyDeviceToDevice);

        }
    }
    xtemp.push_back(x_in);
    ++sols;
    if (sols >= max_sols) {
        ship();
    }
}

void Trajectory::ship() {
    /*
    Moves trajectory stored in device memory to host memory
    */
    // Return if there are no solutions to move
    if (sols == 0) return;

    append(xtemp, dBuffer->ptrAt(), sols, TrajectoryFromDevice);

    // clear xtemp
    xtemp.clear();
    sols = 0;
}


void Trajectory::append(double* x_app, double* data_app, int rows_app, TrajectoryMode_t mode) {
    // Append x_app to x
    x.insert(x.end(), x_app, x_app + rows_app);
    if (mode == TrajectoryFromDevice) {
        // Resize data vector
        data.resize(data.size() + nstored*rows_app);
        // Copy data_in to data vector
        cudaState = cudaMemcpy(&data[data.size()-nstored*rows_app], data_app, nstored*rows_app*sizeof(double), cudaMemcpyDeviceToHost);
        if (cudaState != cudaSuccess) {
            std::cout <<  "Data transfer (device->host) failed.\n";
            exit(-1);
        }
    } else if (mode == TrajectoryFromHost) {
        // Append data_app to data
        data.insert(data.end(), data_app, data_app + nstored*rows_app);
    }
    // Update Trajectory lenght
    len += rows_app;
}


void Trajectory::append(std::vector<double> x_app, double* data_app, int rows_app, TrajectoryMode_t mode) {
    append(x_app.data(), data_app, rows_app, mode);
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

std::vector<double> Trajectory::splitToDouble(std::string s, const std::string sep) {
    std::vector<double> numbers;
    double num;
    size_t pos = 0;
    while ((pos = s.find(sep)) != std::string::npos) {
        try {
        num = std::stod(s.substr(0, pos));
        } catch (std::out_of_range e) {
            num = 0;
        }
        numbers.push_back(num);
        s.erase(0, pos + sep.length());
    }
    if(s.back() == '\n') s.pop_back();
    numbers.push_back(std::stod(s));
    return numbers;
}

// Class method for storing trajectory to file
void Trajectory::toFile(std::string filename) {
    // Ensure host memory is synced with all solutions
    ship();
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
            sprintf(number, "%8.6e", x.at(i));
            file << number << sep;
            int j;
            for (j=0; j<nstored-1; j++) {  // skip last to avoid hanguing separator
                sprintf(number, "%8.6e", data.at(i*nstored + j));
                file << number << sep;
            }
            sprintf(number, "%8.6e", data.at(i*nstored + j));
            file << number << "\n";  // newline after last element
        }
    } else if (extension == "bin" || extension.empty()) {
        std::cout << "TODO: implement support for binary files\n";
        std::cout << "WARNING: "<< filename << " was not written.\n";
    } else {
        std::cout << "WARNING: invalid file extension.\n";
        std::cout << "WARNING: "<< filename << " was not written.\n";
    }
}


void Trajectory::toFile(const char filename[]) {
    toFile(std::string(filename));
}

void Trajectory::print() {
    // Ensure host memory is synced with all solutions
    ship();
    // print header
    std::cout << "time\t";
    for (int j=0; j<nstored; j++) {
        std::cout << j << "\t";
    }
    std::cout << "\n";
    char number[15];
    for (int i=0; i<len; i++) {
        sprintf(number, "%8.6e", x.at(i));
        std::cout << number << "\t";
        int j;
        for (j=0; j<nstored-1; j++) {
            sprintf(number, "%8.6e", data.at(i*nstored + j));
            std::cout << number << "\t";
        }
        sprintf(number, "%8.6e", data.at(i*nstored + j));
            std::cout << number << "\n";
    }
}

void Trajectory::print(int row, int col) {
    // Ensure host memory is synced with all solutions
    ship();
    char number[15];
    if (col == -1){
        sprintf(number, "%8.6e", x.at(row));
        std::cout << number << "\t";
        int j;
        for (j=0; j<nstored-1; j++) {
                sprintf(number, "%8.6e", data.at(row*nstored + j));
                std::cout << number << "\t";
            }
        sprintf(number, "%8.6e", data.at(row*nstored + j));
        std::cout << number << "\n";
    } else if (row == -1) {
        for (int i=0; i<len; i++) {
            sprintf(number, "%8.6e", x.at(i));
            std::cout << number << "\t";
            sprintf(number, "%8.6e", data.at(i*nstored + col));
            std::cout << number << "\n";
        }
    } else {
        throw std::logic_error("Slicing not yet implemented");
    }
}

/*int main() {
    int n = 10;
    std::vector<double> times = {1.2};
    std::vector<double> v_h(n);
    std::vector<double> alt_h(n);
    DevVector<double> v_d(n);

    for (int i=0; i<v_h.size(); i++) {
        v_h[i] = i+1;
    }

    v_d.copyFromHost(&v_h[0], n);

    cudaMemcpy(&alt_h[0], v_d.ptr, v_d.bitsize, cudaMemcpyDeviceToHost);

    for (double num : alt_h) {
        std::cout << "Back and forth: " << num << "\n";
    }

    std::vector<int> selection = {0, 2, 3, -2, -1};

    Trajectory trajectory(n, selection);

    trajectory.initdBuffer();
    for (int i=0; i<n; i++) {
        trajectory.storeSol(1.2, v_d);
    }

    trajectory.print();

    trajectory.toFile("copy.txt");

    return EXIT_SUCCESS;
}*/
