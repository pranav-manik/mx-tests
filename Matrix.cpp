#include <iostream>
#include <vector>


class Matrix {
    public:
        Matrix(size_t rows, size_t cols) : num_rows(rows), num_cols(cols), data(rows, std::vector<double>(cols, 0.0)) {}
    
        // Getters and Setters for the 2D data
        std::vector<double>& operator[](size_t row) { return data[row]; }
        const std::vector<double>& operator[](size_t row) const { return data[row]; }
    
        size_t getNumRows() const { return num_rows; }
        size_t getNumCols() const { return num_cols; }
    
        // Get a row as a vector
        std::vector<double> getRow(size_t row) const {
            return data[row];
        }
    
        // Get a column as a vector
        std::vector<double> getColumn(size_t col) const {
            std::vector<double> column(num_rows);
            for (size_t i = 0; i < num_rows; ++i) {
                column[i] = data[i][col];
            }
            return column;
        }

        //operations
        Matrix operator*(const Matrix& other) const {
            if (getNumCols() != other.getNumRows()) {
                throw std::runtime_error("Matrices cannot be multiplied");
            }

            Matrix result(getNumRows(), other.getNumCols());
            for (size_t i = 0; i < result.getNumRows(); ++i) {
                for (size_t j = 0; j < result.getNumCols(); ++j) {
                    for (size_t k = 0; k < getNumCols(); ++k) {
                        result[i][j] += (*this)[i][k] * other[k][j];
                    }
                }
            }
            return result;
        }
    
    
    private:
        size_t num_rows, num_cols;
        std::vector<std::vector<double>> data;
};