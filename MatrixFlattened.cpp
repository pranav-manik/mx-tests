#include <cstddef>
#include <iostream>
#include <iomanip>
#include <vector>
#include <algorithm>
#include <numeric>
#include <thread>
#include <stdexcept>
#include <random>
#include <mdspan/mdspan.hpp>

class MatrixFlattened {
public:
    using matrix_view_t = Kokkos::mdspan<double, Kokkos::dextents<size_t, 2>>;
    using const_matrix_view_t = Kokkos::mdspan<const double, Kokkos::dextents<size_t, 2>>;

    // Fast RowView implementation
    class RowView {
    public:
        class Iterator {
        public:
            Iterator(const double* data) : data(data) {}
    
            const double& operator*() const { return *data; }
            Iterator& operator++() { ++data; return *this; }
            bool operator!=(const Iterator& other) const { return data != other.data; }
    
        private:
            const double* data;
        };
    
        RowView(const double* data, size_t num_cols) : data(data), num_cols(num_cols) {}
    
        Iterator begin() const { return Iterator(data); }
        Iterator end() const { return Iterator(data + num_cols); }
    
        const double& operator[](size_t col) const { return data[col]; }
    
    private:
        const double* data;
        size_t num_cols;
    };

    // Fast ColView implementation
    class ColView {
    public:
        class Iterator {
        public:
            Iterator(const double* data, size_t stride) 
                : data(data), stride(stride) {}
    
            const double& operator*() const { return *data; }
            Iterator& operator++() { 
                data += stride; 
                return *this; 
            }
            bool operator!=(const Iterator& other) const { return data != other.data; }
    
        private:
            const double* data;
            size_t stride;
        };
    
        ColView(const double* data, size_t num_rows, size_t stride)
            : data(data), num_rows(num_rows), stride(stride) {}
    
        Iterator begin() const { return Iterator(data, stride); }
        Iterator end() const { return Iterator(data + num_rows * stride, stride); }
    
        const double& operator[](size_t row) const { return data[row * stride]; }
        double& operator[](size_t row) { 
            return const_cast<double&>(static_cast<const ColView&>(*this)[row]); 
        }
    
    private:
        const double* data;
        size_t num_rows;
        size_t stride;
    };

    MatrixFlattened(size_t rows, size_t cols) 
        : data(rows * cols, 0.0)
        , matrix_view(data.data(), rows, cols) {}

    // Direct 1D access (for compatibility)
    double& operator[](size_t index) { return data[index]; }
    const double& operator[](size_t index) const { return data[index]; }

    // Clean 2D access using mdspan
    double& operator()(size_t row, size_t col) { 
        return matrix_view(row, col); 
    }
    const double& operator()(size_t row, size_t col) const { 
        return matrix_view(row, col); 
    }

    // Dimension access
    size_t getNumRows() const { return matrix_view.extent(0); }
    size_t getNumCols() const { return matrix_view.extent(1); }

    // Legacy index conversion (still useful for raw pointer arithmetic)
    size_t getIndex(size_t row, size_t col) const { 
        return row * getNumCols() + col; 
    }
    
    void getRowCol(size_t index, size_t& row, size_t& col) const {
        row = index / getNumCols();
        col = index % getNumCols();
    }

    // Fast row/column access using custom implementations
    RowView getRow(size_t row) const {
        return RowView(&data[row * getNumCols()], getNumCols());
    }

    ColView getColumn(size_t col) const {
        return ColView(&data[col], getNumRows(), getNumCols());
    }

    // Alternative mdspan-based row/column access (slower but more flexible)
    auto getRowMdspan(size_t row) const {
        return Kokkos::submdspan(matrix_view, row, Kokkos::full_extent);
    }

    auto getColumnMdspan(size_t col) const {
        return Kokkos::submdspan(matrix_view, Kokkos::full_extent, col);
    }

    // Matrix multiplication with cleaner indexing
    MatrixFlattened operator*(const MatrixFlattened& other) const {
        if (getNumCols() != other.getNumRows()) {
            throw std::runtime_error("Matrices cannot be multiplied");
        }
    
        MatrixFlattened result(getNumRows(), other.getNumCols());
        
        // Cache-friendly loop with cleaner indexing
        for (size_t i = 0; i < result.getNumRows(); ++i) {
            for (size_t k = 0; k < getNumCols(); ++k) {
                double a_ik = matrix_view(i, k);
                for (size_t j = 0; j < result.getNumCols(); ++j) {
                    result.matrix_view(i, j) += a_ik * other.matrix_view(k, j);
                }
            }
        }
        return result;
    }

    // High-performance version with direct access
    MatrixFlattened multiply_direct_access(const MatrixFlattened& other) const {
        if (getNumCols() != other.getNumRows()) {
            throw std::runtime_error("Matrices cannot be multiplied");
        }
    
        MatrixFlattened result(getNumRows(), other.getNumCols());
        
        // Get raw pointers for maximum performance
        const double* a_data = matrix_view.data_handle();
        const double* b_data = other.matrix_view.data_handle();
        double* c_data = result.matrix_view.data_handle();
        
        const size_t M = getNumRows();
        const size_t N = other.getNumCols();
        const size_t K = getNumCols();
        
        for (size_t i = 0; i < M; ++i) {
            for (size_t k = 0; k < K; ++k) {
                double a_ik = a_data[i * K + k];
                for (size_t j = 0; j < N; ++j) {
                    c_data[i * N + j] += a_ik * b_data[k * N + j];
                }
            }
        }
        return result;
    }

    // Vectorized multiplication
    MatrixFlattened multiply_vectorized(const MatrixFlattened& other) const {
        if (getNumCols() != other.getNumRows()) {
            throw std::runtime_error("Matrices cannot be multiplied");
        }
    
        MatrixFlattened result(getNumRows(), other.getNumCols());
        
        const double* a_data = matrix_view.data_handle();
        const double* b_data = other.matrix_view.data_handle();
        double* c_data = result.matrix_view.data_handle();
        
        const size_t M = getNumRows();
        const size_t N = other.getNumCols();
        const size_t K = getNumCols();
        
        for (size_t i = 0; i < M; ++i) {
            for (size_t k = 0; k < K; ++k) {
                const double a_ik = a_data[i * K + k];
                const double* b_row = &b_data[k * N];
                double* c_row = &c_data[i * N];
                
                size_t j = 0;
                
                // Unroll loop by 8 for better vectorization
                for (; j + 7 < N; j += 8) {
                    c_row[j]     += a_ik * b_row[j];
                    c_row[j + 1] += a_ik * b_row[j + 1];
                    c_row[j + 2] += a_ik * b_row[j + 2];
                    c_row[j + 3] += a_ik * b_row[j + 3];
                    c_row[j + 4] += a_ik * b_row[j + 4];
                    c_row[j + 5] += a_ik * b_row[j + 5];
                    c_row[j + 6] += a_ik * b_row[j + 6];
                    c_row[j + 7] += a_ik * b_row[j + 7];
                }
                
                // Handle remaining elements
                for (; j < N; ++j) {
                    c_row[j] += a_ik * b_row[j];
                }
            }
        }
        return result;
    }

    // Parallel multiplication
    MatrixFlattened multiply_parallel_direct(const MatrixFlattened& other) const {
        if (getNumCols() != other.getNumRows()) {
            throw std::runtime_error("Matrices cannot be multiplied");
        }
    
        MatrixFlattened result(getNumRows(), other.getNumCols());
        
        const double* a_data = matrix_view.data_handle();
        const double* b_data = other.matrix_view.data_handle();
        double* c_data = result.matrix_view.data_handle();
        
        const size_t M = getNumRows();
        const size_t N = other.getNumCols();
        const size_t K = getNumCols();
        
        const size_t num_threads = std::thread::hardware_concurrency();
        std::vector<std::thread> threads;
        
        auto worker = [&](size_t start_row, size_t end_row) {
            for (size_t i = start_row; i < end_row; ++i) {
                for (size_t k = 0; k < K; ++k) {
                    const double a_ik = a_data[i * K + k];
                    const double* b_row = &b_data[k * N];
                    double* c_row = &c_data[i * N];
                    
                    size_t j = 0;
                    for (; j + 7 < N; j += 8) {
                        c_row[j]     += a_ik * b_row[j];
                        c_row[j + 1] += a_ik * b_row[j + 1];
                        c_row[j + 2] += a_ik * b_row[j + 2];
                        c_row[j + 3] += a_ik * b_row[j + 3];
                        c_row[j + 4] += a_ik * b_row[j + 4];
                        c_row[j + 5] += a_ik * b_row[j + 5];
                        c_row[j + 6] += a_ik * b_row[j + 6];
                        c_row[j + 7] += a_ik * b_row[j + 7];
                    }
                    for (; j < N; ++j) {
                        c_row[j] += a_ik * b_row[j];
                    }
                }
            }
        };
        
        // Launch threads
        const size_t rows_per_thread = M / num_threads;
        for (size_t t = 0; t < num_threads; ++t) {
            size_t start_row = t * rows_per_thread;
            size_t end_row = (t == num_threads - 1) ? M : start_row + rows_per_thread;
            threads.emplace_back(worker, start_row, end_row);
        }
        
        for (auto& thread : threads) {
            thread.join();
        }
        
        return result;
    }

    // Hybrid optimization: Choose best algorithm based on matrix size
    MatrixFlattened multiply_hybrid(const MatrixFlattened& other) const {
        if (getNumCols() != other.getNumRows()) {
            throw std::runtime_error("Matrices cannot be multiplied");
        }

        const size_t total_ops = getNumRows() * other.getNumCols() * getNumCols();
        
        // Thresholds based on empirical testing
        if (total_ops < 1000) {
            // Small matrices: use simple algorithm
            return operator*(other);
        } else if (total_ops < 100000) {
            // Medium matrices: use vectorized
            return multiply_vectorized(other);
        } else {
            // Large matrices: use parallel
            return multiply_parallel_direct(other);
        }
    }

    // Block-based multiplication for better cache performance
    MatrixFlattened multiply_blocked(const MatrixFlattened& other, size_t block_size = 64) const {
        if (getNumCols() != other.getNumRows()) {
            throw std::runtime_error("Matrices cannot be multiplied");
        }
    
        MatrixFlattened result(getNumRows(), other.getNumCols());
        
        const size_t M = getNumRows();
        const size_t N = other.getNumCols();
        const size_t K = getNumCols();
        
        // Block-wise multiplication
        for (size_t ii = 0; ii < M; ii += block_size) {
            for (size_t jj = 0; jj < N; jj += block_size) {
                for (size_t kk = 0; kk < K; kk += block_size) {
                    // Process block
                    size_t i_end = std::min(ii + block_size, M);
                    size_t j_end = std::min(jj + block_size, N);
                    size_t k_end = std::min(kk + block_size, K);
                    
                    for (size_t i = ii; i < i_end; ++i) {
                        for (size_t k = kk; k < k_end; ++k) {
                            double a_ik = matrix_view(i, k);
                            for (size_t j = jj; j < j_end; ++j) {
                                result.matrix_view(i, j) += a_ik * other.matrix_view(k, j);
                            }
                        }
                    }
                }
            }
        }
        return result;
    }

    // Enhanced parallel multiplication with direct access and better work distribution
    MatrixFlattened multiply_parallel_enhanced(const MatrixFlattened& other) const {
        if (getNumCols() != other.getNumRows()) {
            throw std::runtime_error("Matrices cannot be multiplied");
        }
    
        MatrixFlattened result(getNumRows(), other.getNumCols());
        
        const double* a_data = matrix_view.data_handle();
        const double* b_data = other.matrix_view.data_handle();
        double* c_data = result.matrix_view.data_handle();
        
        const size_t M = getNumRows();
        const size_t N = other.getNumCols();
        const size_t K = getNumCols();
        
        const size_t num_threads = std::thread::hardware_concurrency();
        const size_t chunk_size = std::max(size_t(1), M / (num_threads * 4)); // Dynamic load balancing
        
        std::vector<std::thread> threads;
        std::atomic<size_t> current_row{0};
        
        auto worker = [&]() {
            size_t row;
            while ((row = current_row.fetch_add(chunk_size)) < M) {
                size_t end_row = std::min(row + chunk_size, M);
                
                for (size_t i = row; i < end_row; ++i) {
                    processRowOptimized(i, a_data, b_data, c_data, M, N, K);
                }
            }
        };
        
        // Launch threads
        for (size_t t = 0; t < num_threads; ++t) {
            threads.emplace_back(worker);
        }
        
        for (auto& thread : threads) {
            thread.join();
        }
        
        return result;
    }

    // Access to the underlying mdspan view
    const matrix_view_t& view() const { return matrix_view; }
    matrix_view_t& view() { return matrix_view; }

    // Access to raw data (for interop)
    const double* data_ptr() const { return matrix_view.data_handle(); }
    double* data_ptr() { return matrix_view.data_handle(); }

    // Utility functions for testing and debugging
    void fill(double value) {
        std::fill(data.begin(), data.end(), value);
    }
    
    void fill_random(double min_val = 0.0, double max_val = 1.0) {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<double> dis(min_val, max_val);
        for (auto& val : data) {
            val = dis(gen);
        }
    }
    
    void fill_identity() {
        fill(0.0);
        size_t min_dim = std::min(getNumRows(), getNumCols());
        for (size_t i = 0; i < min_dim; ++i) {
            matrix_view(i, i) = 1.0;
        }
    }

    // Print matrix for debugging (only for small matrices)
    void print(const std::string& name = "") const {
        if (!name.empty()) {
            std::cout << name << ":\n";
        }
        for (size_t i = 0; i < getNumRows(); ++i) {
            for (size_t j = 0; j < getNumCols(); ++j) {
                std::cout << std::fixed << std::setprecision(3) << matrix_view(i, j) << " ";
            }
            std::cout << "\n";
        }
        std::cout << "\n";
    }

    // Element-wise operations
    MatrixFlattened& operator+=(const MatrixFlattened& other) {
        if (getNumRows() != other.getNumRows() || getNumCols() != other.getNumCols()) {
            throw std::runtime_error("Matrix dimensions must match for addition");
        }
        
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] += other.data[i];
        }
        return *this;
    }

    MatrixFlattened operator+(const MatrixFlattened& other) const {
        MatrixFlattened result = *this;
        result += other;
        return result;
    }

    MatrixFlattened& operator*=(double scalar) {
        for (auto& val : data) {
            val *= scalar;
        }
        return *this;
    }

    MatrixFlattened operator*(double scalar) const {
        MatrixFlattened result = *this;
        result *= scalar;
        return result;
    }

private:
    std::vector<double> data;
    matrix_view_t matrix_view;

    // Helper function for optimized row processing
    void processRowOptimized(size_t i, const double* a_data, const double* b_data, 
        double* c_data, size_t M, size_t N, size_t K) const {
        for (size_t k = 0; k < K; ++k) {
            const double a_ik = a_data[i * K + k];
            const double* b_row = &b_data[k * N];
            double* c_row = &c_data[i * N];

            size_t j = 0;

            // Aggressive unrolling for maximum performance
            for (; j + 15 < N; j += 16) {
                c_row[j]      += a_ik * b_row[j];
                c_row[j + 1]  += a_ik * b_row[j + 1];
                c_row[j + 2]  += a_ik * b_row[j + 2];
                c_row[j + 3]  += a_ik * b_row[j + 3];
                c_row[j + 4]  += a_ik * b_row[j + 4];
                c_row[j + 5]  += a_ik * b_row[j + 5];
                c_row[j + 6]  += a_ik * b_row[j + 6];
                c_row[j + 7]  += a_ik * b_row[j + 7];
                c_row[j + 8]  += a_ik * b_row[j + 8];
                c_row[j + 9]  += a_ik * b_row[j + 9];
                c_row[j + 10] += a_ik * b_row[j + 10];
                c_row[j + 11] += a_ik * b_row[j + 11];
                c_row[j + 12] += a_ik * b_row[j + 12];
                c_row[j + 13] += a_ik * b_row[j + 13];
                c_row[j + 14] += a_ik * b_row[j + 14];
                c_row[j + 15] += a_ik * b_row[j + 15];
            }

            // Clean up remaining elements
            for (; j < N; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
};