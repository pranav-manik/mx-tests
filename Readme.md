________________________________________________________________________________________________________________
3x4 Matrix

Matrix class - populate data: 12 microseconds
2D data:
0 1 2 3 
4 5 6 7 
8 9 10 11 
Matrix class - Retrieving data: 131 microseconds

Flattened Matrix class - populate data: 2 microseconds

Flattened data:
0 1 2 3 4 5 6 7 8 9 10 11 
Flattened Matrix class - retrieve data: 78 microseconds

Testing speed of retrieving rows and columns:
Matrix class - Retrieving rows: 4 microseconds
Matrix class - Retrieving columns: 4 microseconds

MatrixFlattened class - Retrieving rows: 2 microseconds
MatrixFlattened class - Retrieving cols: 2 microseconds
________________________________________________________________________________________________________________
1000x1024 Matrix
Matrix class - populate data: 17297 microseconds
2D data:
Matrix class - Retrieving data: 4537 microseconds

Flattened Matrix class - populate data: 18574 microseconds

Flattened data:
Flattened Matrix class - retrieve data: 4509 microseconds

Testing speed of retrieving rows and columns:
Matrix class - Retrieving rows: 6881 microseconds
Matrix class - Retrieving columns: 16330 microseconds

MatrixFlattened class - Retrieving rows: 5 microseconds
MatrixFlattened class - Retrieving cols: 5 microseconds



MDSPAN TESTS
________________________________________________________________________________________________________________
Matrix class - populate data: 11943 microseconds
2D data:
Matrix class - Retrieving data: 3 microseconds

Flattened Matrix class - populate data: 74458 microseconds

Flattened data:
Flattened Matrix class - retrieve data: 0 microseconds

Testing speed of retrieving rows and columns:
Matrix class - Retrieving rows: 4423 microseconds
Matrix class - Retrieving columns: 12773 microseconds

MatrixFlattened class - Retrieving rows: 102 microseconds
MatrixFlattened class - Retrieving cols: 124 microseconds

Matrix class - Matrix Multiplication: 64031 microseconds
MatrixFlattened class - Matrix Multiplication: 624036 microseconds
=== MatrixFlattened Vectorized Multiplication Tests ===

Testing vectorized multiplication correctness with small matrices...
Matrix A:
1 2 3 
4 5 6 
7 8 9 

Matrix B:
2 4 6 
4 6 8 
6 8 10 

Original result:
28 40 52 
64 94 124 
100 148 196 

Vectorized result:
28 40 52 
64 94 124 
100 148 196 
✓ Small matrix test passed!
--------------------------------------------------
Testing MatrixFlattened multiplication methods on 200x200 matrices...

Original multiplication: 645138 microseconds
Vectorized multiplication: 6335 microseconds
Speedup: 101.837x

Verifying correctness...
✓ All results match! Maximum difference: 0

--------------------------------------------------
Testing vectorized multiplication with different matrix sizes...

Matrix size: 50x50
  Original: 11ms, Vectorized: 0ms, Speedup: 0x
  Correctness: ✓

Matrix size: 100x100
  Original: 82ms, Vectorized: 0ms, Speedup: 0x
  Correctness: ✓

Matrix size: 200x200
  Original: 694ms, Vectorized: 6ms, Speedup: 115.667x
  Correctness: ✓

Matrix size: 300x300
  Original: 2180ms, Vectorized: 19ms, Speedup: 114.737x
  Correctness: ✓

Matrix size: 500x500
  Original: 10376ms, Vectorized: 90ms, Speedup: 115.289x
  Correctness: ✓

=== All tests completed ===
=== MatrixFlattened Direct Access Multiplication Tests ===

Testing direct access multiplication correctness with small matrices...
Matrix A (2x3):
  1   2   3 
  4   5   6 

Matrix B (3x2):
  7   8 
  9  10 
 11  12 

Expected result (2x2): [58, 64; 139, 154]

Original multiplication result:
    58     64 
   139    154 

Direct access multiplication result:
    58     64 
   139    154 

Correctness check:
  Original vs Expected: ✓
  Direct vs Expected:   ✓
------------------------------------------------------------
Testing MatrixFlattened multiplication methods on 250x250 matrices...

Original multiplication:      1265933 microseconds
Vectorized multiplication:      11166 microseconds
Direct access multiplication:   21818 microseconds
Parallelized multiplication:     3589 microseconds

Performance Analysis:
  Vectorized vs Original:     113.37x speedup
  Original vs Direct:         58.02x speedup
  Direct vs Vectorized:       1.95x speedup
  Direct vs Parallelized:     6.08x speedup
  Vectorized vs Parallelized: 3.11x speedup

Verifying correctness...
  Vectorized vs Original: ✓ (max diff: 0.00e+00)
  Direct vs Original:     ✓ (max diff: 0.00e+00)

------------------------------------------------------------
Testing direct access with non-square matrices...

Testing 50x75 * 75x60 matrices
  Original:  18281μs, Direct:    342μs, Speedup: 53.45x, Correct: ✓
Testing 100x25 * 25x80 matrices
  Original:  16218μs, Direct:    324μs, Speedup: 50.06x, Correct: ✓
Testing 30x120 * 120x45 matrices
  Original:  13515μs, Direct:    269μs, Speedup: 50.24x, Correct: ✓
Testing 75x40 * 40x90 matrices
  Original:  21848μs, Direct:    419μs, Speedup: 52.14x, Correct: ✓

------------------------------------------------------------
Testing direct access performance scaling...

  Size  Original(ms)  Direct(ms)   Speedup   Correct
----------------------------------------------------
    50          10           0      0.00         ✓
   100          80           1     80.00         ✓
   200         641          11     58.27         ✓
   300        2307          37     62.35         ✓
   400        5444          90     60.49         ✓
   500       10051         190     52.90         ✓

------------------------------------------------------------
=== All direct access tests completed ===
