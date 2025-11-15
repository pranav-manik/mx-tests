#include <iostream>
#include <vector>
#include <chrono>
#include <iostream>
#include <random>
#include <cmath>
#include <cassert>
#include <iomanip>
#include "Matrix.cpp"
#include "MatrixFlattened.cpp"

bool SHOW_MX = false;
size_t mx_rows = 1000;
size_t mx_cols  = 1024;


void testMatrixMultiplication() {
    size_t matrix_size = 200;

    // Create two random matrices
    Matrix m1(matrix_size, matrix_size);
    Matrix m2(matrix_size, matrix_size);

    for (size_t i = 0; i < m1.getNumRows(); ++i) {
        for (size_t j = 0; j < m1.getNumCols(); ++j) {
            m1[i][j] = static_cast<double>(rand() % 100);
            m2[i][j] = static_cast<double>(rand() % 100);
        }
    }

    MatrixFlattened mf1(matrix_size, matrix_size);
    MatrixFlattened mf2(matrix_size, matrix_size);

    for (size_t i = 0; i < mf1.getNumRows(); ++i) {
        for (size_t j = 0; j < mf1.getNumCols(); ++j) {
            mf1(i, j) = static_cast<double>(rand() % 100);
            mf2(i, j) = static_cast<double>(rand() % 100);
        }
    }

    // Test matrix multiplication for Matrix class
    auto start = std::chrono::high_resolution_clock::now();
    Matrix result_m = m1 * m2;
    auto end = std::chrono::high_resolution_clock::now();
    std::cout << "Matrix class - Matrix Multiplication: "
              << std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() << " microseconds\n";

    // Test matrix multiplication for MatrixFlattened class
    start = std::chrono::high_resolution_clock::now();
    MatrixFlattened result_mf = mf1 * mf2;
    end = std::chrono::high_resolution_clock::now();
    std::cout << "MatrixFlattened class - Matrix Multiplication: "
              << std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() << " microseconds\n";
}


// Test Vectorization Multiplication operations
void testVectorizedMultiplication() {
    size_t matrix_size = 200;
    
    // Use a proper random number generator for consistent results
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dis(0.0, 100.0);

    // Create two random MatrixFlattened matrices
    MatrixFlattened mf1(matrix_size, matrix_size);
    MatrixFlattened mf2(matrix_size, matrix_size);

    // Fill matrices with random values
    for (size_t i = 0; i < mf1.getNumRows(); ++i) {
        for (size_t j = 0; j < mf1.getNumCols(); ++j) {
            mf1(i, j) = dis(gen);
            mf2(i, j) = dis(gen);
        }
    }

    std::cout << "Testing MatrixFlattened multiplication methods on " 
              << matrix_size << "x" << matrix_size << " matrices...\n\n";

    // Test original matrix multiplication
    auto start = std::chrono::high_resolution_clock::now();
    MatrixFlattened result_original = mf1 * mf2;
    auto end = std::chrono::high_resolution_clock::now();
    auto original_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    std::cout << "Original multiplication: " << original_time << " microseconds\n";

    // Test vectorized matrix multiplication
    start = std::chrono::high_resolution_clock::now();
    MatrixFlattened result_vectorized = mf1.multiply_vectorized(mf2);
    end = std::chrono::high_resolution_clock::now();
    auto vectorized_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    std::cout << "Vectorized multiplication: " << vectorized_time << " microseconds\n";

    // Calculate speedup
    double speedup = static_cast<double>(original_time) / vectorized_time;
    std::cout << "Speedup: " << speedup << "x\n\n";

    // Verify correctness by comparing results
    std::cout << "Verifying correctness...\n";
    bool results_match = true;
    double max_difference = 0.0;
    const double tolerance = 1e-10;

    for (size_t i = 0; i < result_original.getNumRows(); ++i) {
        for (size_t j = 0; j < result_original.getNumCols(); ++j) {
            double diff = std::abs(result_original(i, j) - result_vectorized(i, j));
            max_difference = std::max(max_difference, diff);
            
            if (diff > tolerance) {
                results_match = false;
                std::cout << "Mismatch at (" << i << ", " << j << "): "
                          << "Original = " << result_original(i, j)
                          << ", Vectorized = " << result_vectorized(i, j)
                          << ", Diff = " << diff << "\n";
                // Only show first few mismatches
                if (!results_match) break;
            }
        }
        if (!results_match) break;
    }

    if (results_match) {
        std::cout << "✓ All results match! Maximum difference: " << max_difference << "\n";
    } else {
        std::cout << "✗ Results don't match!\n";
    }

    std::cout << "\n" << std::string(50, '-') << "\n";
}


// Direct access multiplication tests
void testDirectAccessMultiplication() {
    size_t matrix_size = 250;
    
    // Use a proper random number generator
    std::random_device rd;
    std::mt19937 gen(42); // Fixed seed for reproducible results
    std::uniform_real_distribution<double> dis(-50.0, 50.0);

    // Create two random MatrixFlattened matrices
    MatrixFlattened mf1(matrix_size, matrix_size);
    MatrixFlattened mf2(matrix_size, matrix_size);

    // Fill matrices with random values
    for (size_t i = 0; i < mf1.getNumRows(); ++i) {
        for (size_t j = 0; j < mf1.getNumCols(); ++j) {
            mf1(i, j) = dis(gen);
            mf2(i, j) = dis(gen);
        }
    }

    std::cout << "Testing MatrixFlattened multiplication methods on " 
              << matrix_size << "x" << matrix_size << " matrices...\n\n";

    // Test original matrix multiplication
    auto start = std::chrono::high_resolution_clock::now();
    MatrixFlattened result_original = mf1 * mf2;
    auto end = std::chrono::high_resolution_clock::now();
    auto original_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    std::cout << "Original multiplication:     " << std::setw(8) << original_time << " microseconds\n";

    // Test vectorized matrix multiplication
    start = std::chrono::high_resolution_clock::now();
    MatrixFlattened result_vectorized = mf1.multiply_vectorized(mf2);
    end = std::chrono::high_resolution_clock::now();
    auto vectorized_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    std::cout << "Vectorized multiplication:   " << std::setw(8) << vectorized_time << " microseconds\n";

    // Test direct access matrix multiplication
    start = std::chrono::high_resolution_clock::now();
    MatrixFlattened result_direct = mf1.multiply_direct_access(mf2);
    end = std::chrono::high_resolution_clock::now();
    auto direct_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    std::cout << "Direct access multiplication:" << std::setw(8) << direct_time << " microseconds\n";

    // Test direct access matrix multiplication with parallelization
    start = std::chrono::high_resolution_clock::now();
    MatrixFlattened result_mult_par_direct = mf1.multiply_parallel_direct(mf2);
    end = std::chrono::high_resolution_clock::now();
    auto parallelized_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    std::cout << "Parallelized multiplication:" << std::setw(9) << parallelized_time << " microseconds\n\n";

    // Calculate speedups
    double vectorized_speedup = static_cast<double>(original_time) / vectorized_time;
    double direct_speedup = static_cast<double>(original_time) / direct_time;
    // double direct_vs_vectorized = static_cast<double>(vectorized_time) / direct_time;
    double direct_vs_vectorized = static_cast<double>(direct_time) / vectorized_time;
    double direct_vs_parallel = static_cast<double>(direct_time) / parallelized_time;
    double vectorized_vs_parallel = static_cast<double>(vectorized_time) / parallelized_time;
    
    std::cout << "Performance Analysis:\n";
    std::cout << "  Vectorized vs Original:     " << std::fixed << std::setprecision(2) << vectorized_speedup << "x speedup\n";
    std::cout << "  Original vs Direct:         " << std::fixed << std::setprecision(2) << direct_speedup << "x speedup\n";
    std::cout << "  Direct vs Vectorized:       " << std::fixed << std::setprecision(2) << direct_vs_vectorized << "x speedup\n";
    std::cout << "  Direct vs Parallelized:     " << std::fixed << std::setprecision(2) << direct_vs_parallel << "x speedup\n";
    std::cout << "  Vectorized vs Parallelized: " << std::fixed << std::setprecision(2) << vectorized_vs_parallel << "x speedup\n\n";

    // Verify correctness by comparing all three results
    std::cout << "Verifying correctness...\n";
    bool vectorized_matches = true;
    bool direct_matches = true;
    double max_vectorized_diff = 0.0;
    double max_direct_diff = 0.0;
    const double tolerance = 1e-10;

    for (size_t i = 0; i < result_original.getNumRows(); ++i) {
        for (size_t j = 0; j < result_original.getNumCols(); ++j) {
            // Check vectorized vs original
            double vectorized_diff = std::abs(result_original(i, j) - result_vectorized(i, j));
            max_vectorized_diff = std::max(max_vectorized_diff, vectorized_diff);
            if (vectorized_diff > tolerance) {
                vectorized_matches = false;
            }
            
            // Check direct vs original
            double direct_diff = std::abs(result_original(i, j) - result_direct(i, j));
            max_direct_diff = std::max(max_direct_diff, direct_diff);
            if (direct_diff > tolerance) {
                direct_matches = false;
            }
        }
    }

    std::cout << "  Vectorized vs Original: " << (vectorized_matches ? "✓" : "✗") 
              << " (max diff: " << std::scientific << max_vectorized_diff << ")\n";
    std::cout << "  Direct vs Original:     " << (direct_matches ? "✓" : "✗") 
              << " (max diff: " << std::scientific << max_direct_diff << ")\n";

    std::cout << "\n" << std::string(60, '-') << "\n";
}

void testDirectAccessCorrectnessSmall() {
    std::cout << "Testing direct access multiplication correctness with small matrices...\n";
    
    // Test with a small, manually verifiable matrix
    MatrixFlattened a(2, 3);
    MatrixFlattened b(3, 2);
    
    // Matrix A (2x3):
    // [1, 2, 3]
    // [4, 5, 6]
    a(0, 0) = 1; a(0, 1) = 2; a(0, 2) = 3;
    a(1, 0) = 4; a(1, 1) = 5; a(1, 2) = 6;
    
    // Matrix B (3x2):
    // [7,  8]
    // [9, 10]
    // [11,12]
    b(0, 0) = 7;  b(0, 1) = 8;
    b(1, 0) = 9;  b(1, 1) = 10;
    b(2, 0) = 11; b(2, 1) = 12;
    
    // Expected result (2x2):
    // [58, 64]   // 1*7 + 2*9 + 3*11 = 7+18+33 = 58,  1*8 + 2*10 + 3*12 = 8+20+36 = 64
    // [139,154]  // 4*7 + 5*9 + 6*11 = 28+45+66 = 139, 4*8 + 5*10 + 6*12 = 32+50+72 = 154
    
    std::cout << "Matrix A (2x3):\n";
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            std::cout << std::setw(3) << a(i, j) << " ";
        }
        std::cout << "\n";
    }
    
    std::cout << "\nMatrix B (3x2):\n";
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 2; ++j) {
            std::cout << std::setw(3) << b(i, j) << " ";
        }
        std::cout << "\n";
    }

    MatrixFlattened result_original = a * b;
    MatrixFlattened result_direct = a.multiply_direct_access(b);
    
    std::cout << "\nExpected result (2x2): [58, 64; 139, 154]\n";
    
    std::cout << "\nOriginal multiplication result:\n";
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 2; ++j) {
            std::cout << std::setw(6) << result_original(i, j) << " ";
        }
        std::cout << "\n";
    }
    
    std::cout << "\nDirect access multiplication result:\n";
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 2; ++j) {
            std::cout << std::setw(6) << result_direct(i, j) << " ";
        }
        std::cout << "\n";
    }
    
    // Verify expected values
    double expected[2][2] = {{58, 64}, {139, 154}};
    bool original_correct = true;
    bool direct_correct = true;
    
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 2; ++j) {
            if (std::abs(result_original(i, j) - expected[i][j]) > 1e-10) {
                original_correct = false;
            }
            if (std::abs(result_direct(i, j) - expected[i][j]) > 1e-10) {
                direct_correct = false;
            }
        }
    }
    
    std::cout << "\nCorrectness check:\n";
    std::cout << "  Original vs Expected: " << (original_correct ? "✓" : "✗") << "\n";
    std::cout << "  Direct vs Expected:   " << (direct_correct ? "✓" : "✗") << "\n";
    std::cout << std::string(60, '-') << "\n";
}

void testDirectAccessWithNonSquareMatrices() {
    std::cout << "Testing direct access with non-square matrices...\n\n";
    
    std::random_device rd;
    std::mt19937 gen(123);
    std::uniform_real_distribution<double> dis(-10.0, 10.0);
    
    // Test different matrix dimension combinations
    std::vector<std::tuple<size_t, size_t, size_t>> test_cases = {
        {50, 75, 60},   // 50x75 * 75x60
        {100, 25, 80},  // 100x25 * 25x80
        {30, 120, 45},  // 30x120 * 120x45
        {75, 40, 90}    // 75x40 * 40x90
    };
    
    for (auto& [rows_a, cols_a_rows_b, cols_b] : test_cases) {
        std::cout << "Testing " << rows_a << "x" << cols_a_rows_b 
                  << " * " << cols_a_rows_b << "x" << cols_b << " matrices\n";
        
        MatrixFlattened a(rows_a, cols_a_rows_b);
        MatrixFlattened b(cols_a_rows_b, cols_b);
        
        // Fill with random values
        for (size_t i = 0; i < rows_a; ++i) {
            for (size_t j = 0; j < cols_a_rows_b; ++j) {
                a(i, j) = dis(gen);
            }
        }
        for (size_t i = 0; i < cols_a_rows_b; ++i) {
            for (size_t j = 0; j < cols_b; ++j) {
                b(i, j) = dis(gen);
            }
        }
        
        // Time and compare
        auto start = std::chrono::high_resolution_clock::now();
        MatrixFlattened result_original = a * b;
        auto end = std::chrono::high_resolution_clock::now();
        auto original_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
        
        start = std::chrono::high_resolution_clock::now();
        MatrixFlattened result_direct = a.multiply_direct_access(b);
        end = std::chrono::high_resolution_clock::now();
        auto direct_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
        
        double speedup = direct_time > 0 ? static_cast<double>(original_time) / direct_time : 0.0;
        
        // Verify correctness
        bool correct = true;
        double max_diff = 0.0;
        for (size_t i = 0; i < rows_a && correct; ++i) {
            for (size_t j = 0; j < cols_b && correct; ++j) {
                double diff = std::abs(result_original(i, j) - result_direct(i, j));
                max_diff = std::max(max_diff, diff);
                if (diff > 1e-10) {
                    correct = false;
                }
            }
        }
        
        std::cout << "  Original: " << std::setw(6) << original_time << "μs, "
                  << "Direct: " << std::setw(6) << direct_time << "μs, "
                  << "Speedup: " << std::fixed << std::setprecision(2) << speedup << "x, "
                  << "Correct: " << (correct ? "✓" : "✗") << "\n";
    }
    
    std::cout << "\n" << std::string(60, '-') << "\n";
}

void testDirectAccessPerformanceScaling() {
    std::cout << "Testing direct access performance scaling...\n\n";
    
    std::vector<size_t> sizes = {50, 100, 200, 300, 400, 500};
    
    std::cout << std::setw(6) << "Size" << std::setw(14) << "Original(ms)" 
              << std::setw(12) << "Direct(ms)" << std::setw(10) << "Speedup" 
              << std::setw(10) << "Correct" << "\n";
    std::cout << std::string(52, '-') << "\n";
    
    for (size_t size : sizes) {
        MatrixFlattened m1(size, size);
        MatrixFlattened m2(size, size);
        
        // Fill with simple pattern for consistent performance
        for (size_t i = 0; i < size; ++i) {
            for (size_t j = 0; j < size; ++j) {
                m1(i, j) = static_cast<double>(i + j + 1);
                m2(i, j) = static_cast<double>(i * 2 + j + 1);
            }
        }
        
        // Time original
        auto start = std::chrono::high_resolution_clock::now();
        MatrixFlattened result1 = m1 * m2;
        auto end = std::chrono::high_resolution_clock::now();
        auto original_time = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        
        // Time direct access
        start = std::chrono::high_resolution_clock::now();
        MatrixFlattened result2 = m1.multiply_direct_access(m2);
        end = std::chrono::high_resolution_clock::now();
        auto direct_time = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        
        double speedup = direct_time > 0 ? static_cast<double>(original_time) / direct_time : 0.0;
        
        // Quick correctness check
        bool correct = true;
        for (size_t i = 0; i < std::min(size_t(10), size) && correct; ++i) {
            for (size_t j = 0; j < std::min(size_t(10), size) && correct; ++j) {
                if (std::abs(result1(i, j) - result2(i, j)) > 1e-10) {
                    correct = false;
                }
            }
        }
        
        std::cout << std::setw(6) << size << std::setw(12) << original_time 
                  << std::setw(12) << direct_time << std::setw(10) << std::fixed 
                  << std::setprecision(2) << speedup << std::setw(12) 
                  << (correct ? "✓" : "✗") << "\n";
    }
    
    std::cout << "\n" << std::string(60, '-') << "\n";
}

// Main test function for direct access
void runDirectAccessTests() {
    std::cout << "=== MatrixFlattened Direct Access Multiplication Tests ===\n\n";
    
    testDirectAccessCorrectnessSmall();
    testDirectAccessMultiplication();
    testDirectAccessWithNonSquareMatrices();
    testDirectAccessPerformanceScaling();
    
    std::cout << "=== All direct access tests completed ===\n";
}

void testVectorizedCorrectnessSmall() {
    std::cout << "Testing vectorized multiplication correctness with small matrices...\n";
    
    // Test with a small, known matrix
    MatrixFlattened a(3, 3);
    MatrixFlattened b(3, 3);
    
    // Initialize with known values
    // Matrix A:
    // [1, 2, 3]
    // [4, 5, 6]
    // [7, 8, 9]
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            a(i, j) = i * 3 + j + 1;
            b(i, j) = (i + j + 1) * 2;  // Different pattern for B
        }
    }
    
    std::cout << "Matrix A:\n";
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            std::cout << a(i, j) << " ";
        }
        std::cout << "\n";
    }
    
    std::cout << "\nMatrix B:\n";
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            std::cout << b(i, j) << " ";
        }
        std::cout << "\n";
    }

    MatrixFlattened result_original = a * b;
    MatrixFlattened result_vectorized = a.multiply_vectorized(b);
    
    std::cout << "\nOriginal result:\n";
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            std::cout << result_original(i, j) << " ";
        }
        std::cout << "\n";
    }
    
    std::cout << "\nVectorized result:\n";
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            std::cout << result_vectorized(i, j) << " ";
        }
        std::cout << "\n";
    }
    
    // Check if results match
    bool match = true;
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            if (std::abs(result_original(i, j) - result_vectorized(i, j)) > 1e-10) {
                match = false;
                break;
            }
        }
        if (!match) break;
    }
    
    std::cout << (match ? "✓ Small matrix test passed!\n" : "✗ Small matrix test failed!\n");
    std::cout << std::string(50, '-') << "\n";
}

void testVectorizedWithDifferentSizes() {
    std::cout << "Testing vectorized multiplication with different matrix sizes...\n\n";
    
    std::vector<size_t> sizes = {50, 100, 200, 300, 500};
    
    for (size_t size : sizes) {
        std::cout << "Matrix size: " << size << "x" << size << "\n";
        
        MatrixFlattened m1(size, size);
        MatrixFlattened m2(size, size);
        
        // Fill with simple pattern for speed
        for (size_t i = 0; i < size; ++i) {
            for (size_t j = 0; j < size; ++j) {
                m1(i, j) = static_cast<double>(i + j);
                m2(i, j) = static_cast<double>(i * j + 1);
            }
        }
        
        // Time original
        auto start = std::chrono::high_resolution_clock::now();
        MatrixFlattened result1 = m1 * m2;
        auto end = std::chrono::high_resolution_clock::now();
        auto original_time = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        
        // Time vectorized
        start = std::chrono::high_resolution_clock::now();
        MatrixFlattened result2 = m1.multiply_vectorized(m2);
        end = std::chrono::high_resolution_clock::now();
        auto vectorized_time = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        
        double speedup = vectorized_time > 0 ? static_cast<double>(original_time) / vectorized_time : 0.0;
        
        std::cout << "  Original: " << original_time << "ms, "
                  << "Vectorized: " << vectorized_time << "ms, "
                  << "Speedup: " << speedup << "x\n";
        
        // Quick correctness check on a few elements
        bool correct = true;
        for (size_t i = 0; i < std::min(size_t(5), size); ++i) {
            for (size_t j = 0; j < std::min(size_t(5), size); ++j) {
                if (std::abs(result1(i, j) - result2(i, j)) > 1e-10) {
                    correct = false;
                    break;
                }
            }
            if (!correct) break;
        }
        std::cout << "  Correctness: " << (correct ? "✓" : "✗") << "\n\n";
    }
}

// Main test function
void runVectorizedTests() {
    std::cout << "=== MatrixFlattened Vectorized Multiplication Tests ===\n\n";
    
    testVectorizedCorrectnessSmall();
    testVectorizedMultiplication();
    testVectorizedWithDifferentSizes();
    
    std::cout << "=== All tests completed ===\n";
}

int main() {
    // Test the Matrix class
    auto start = std::chrono::high_resolution_clock::now();
    Matrix m(mx_rows, mx_cols);
    for (size_t i = 0; i < m.getNumRows(); ++i) {
        for (size_t j = 0; j < m.getNumCols(); ++j) {
            m[i][j] = static_cast<double>(i * m.getNumCols() + j);
        }
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::cout << "Matrix class - populate data: "
              << std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() << " microseconds\n";

    start = std::chrono::high_resolution_clock::now();
    // Access the 2D data
    std::cout << "2D data:\n";
    for (size_t i = 0; i < m.getNumRows(); ++i) {
        if (SHOW_MX) {
            for (size_t j = 0; j < m.getNumCols(); ++j) {
                std::cout << m[i][j] << " ";
            }
            std::cout << "\n";
        }
    }
    end = std::chrono::high_resolution_clock::now();
    std::cout << "Matrix class - Retrieving data: "
              << std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() << " microseconds\n\n";
    

    start = std::chrono::high_resolution_clock::now();
    // Test the MatrixFlattened class
    MatrixFlattened mf(mx_rows, mx_cols);
    for (size_t i = 0; i < mf.getNumRows(); ++i) {
        for (size_t j = 0; j < mf.getNumCols(); ++j) {
            // mf[mf.getIndex(i, j)] = static_cast<double>(mf.getIndex(i, j));
            mf(i, j) = static_cast<double>(mf.getIndex(i, j));
            // mf(i, j) = static_cast<double>(mf(i, j));
        }
    }
    end = std::chrono::high_resolution_clock::now();
    std::cout << "Flattened Matrix class - populate data: "
              << std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() << " microseconds\n";


    start = std::chrono::high_resolution_clock::now();
    // Access the flattened data
    std::cout << "\nFlattened data:\n";
    if (SHOW_MX) {
        for (size_t i = 0; i < mf.getNumRows() * mf.getNumCols(); ++i) {
            std::cout << mf[i] << " ";
        }
        std::cout << "\n";
    }
    end = std::chrono::high_resolution_clock::now();
    std::cout << "Flattened Matrix class - retrieve data: "
              << std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() << " microseconds\n";




    // Test the speed of retrieving rows and columns
    std::cout << "\nTesting speed of retrieving rows and columns:\n";
    // Matrix class
    start = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < m.getNumRows(); ++i) {
        auto row = m.getRow(i);
        (void)row; // Avoid unused variable warning
        if (SHOW_MX) {
            for (size_t i = 0; i < m.getNumCols(); ++i) {
                std::cout << row[i] << " ";
            }
            std::cout << '\n';
        }
    }
    end = std::chrono::high_resolution_clock::now();
    std::cout << "Matrix class - Retrieving rows: "
              << std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() << " microseconds\n";

    start = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < m.getNumCols(); ++i) {
        auto col = m.getColumn(i);
        (void)col; // Avoid unused variable warning
        if (SHOW_MX) {
            for (size_t i = 0; i < mf.getNumRows(); ++i) {
                std::cout << col[i] << " ";
            }
            std::cout << '\n';
        }
    }
    end = std::chrono::high_resolution_clock::now();
    std::cout << "Matrix class - Retrieving columns: "
              << std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() << " microseconds\n\n";

    // MatrixFlattened class
    start = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < mf.getNumRows(); ++i) {
        auto row = mf.getRow(i);
        if (SHOW_MX) {
            for (size_t i = 0; i < mf.getNumCols(); ++i) {
                std::cout << row[i] << " ";
            }
            std::cout << '\n';
        }
    }
    end = std::chrono::high_resolution_clock::now();
    std::cout << "MatrixFlattened class - Retrieving rows: "
              << std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() << " microseconds\n";

    // MatrixFlattened class
    start = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < mf.getNumCols(); ++i) {
        auto col = mf.getColumn(i);
        (void)col; // Avoid unused variable warning
        if (SHOW_MX) {
            for (size_t i = 0; i < mf.getNumRows(); ++i) {
                std::cout << col[i] << " ";
            }
            std::cout << '\n';
        }
    }
    end = std::chrono::high_resolution_clock::now();
    std::cout << "MatrixFlattened class - Retrieving cols: "
              << std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() << " microseconds\n\n";


    testMatrixMultiplication();
    runVectorizedTests();
    runDirectAccessTests();
    return 0;
}
