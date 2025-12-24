"""
Example Test Cases for Multi-Agent Parallelization System
"""

# Test Case 1: Simple Loop with Reduction
SIMPLE_REDUCTION = """
#include <stdio.h>
#define N 1000000

int main() {
    int i;
    double sum = 0.0;
    
    for (i = 0; i < N; i++) {
        sum += i;
    }
    
    printf("Sum: %f\\n", sum);
    return 0;
}
"""

# Expected transformation:
# #pragma omp parallel for reduction(+:sum)

# Test Case 2: Matrix Multiplication
MATRIX_MULTIPLY = """
#include <stdio.h>
#define N 1000

int main() {
    int i, j, k;
    double A[N][N], B[N][N], C[N][N];
    
    // Initialize matrices
    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) {
            A[i][j] = i + j;
            B[i][j] = i - j;
            C[i][j] = 0.0;
        }
    }
    
    // Matrix multiplication
    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) {
            for (k = 0; k < N; k++) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
    
    return 0;
}
"""

# Expected transformation:
# #pragma omp parallel for private(i,j,k)
# Possibly collapse(2) for outer loops

# Test Case 3: Loop with Dependencies (NOT parallelizable)
LOOP_DEPENDENCY = """
#include <stdio.h>
#define N 1000

int main() {
    int i;
    double arr[N];
    
    arr[0] = 1.0;
    
    // Loop-carried dependency: arr[i] depends on arr[i-1]
    for (i = 1; i < N; i++) {
        arr[i] = arr[i-1] + 0.5;
    }
    
    return 0;
}
"""

# Expected: Should NOT be parallelized due to loop-carried dependency

# Test Case 4: Independent Loop Iterations
INDEPENDENT_LOOPS = """
#include <stdio.h>
#include <math.h>
#define N 100000

int main() {
    int i;
    double input[N], output[N];
    
    // Initialize
    for (i = 0; i < N; i++) {
        input[i] = i * 0.1;
    }
    
    // Fully independent iterations
    for (i = 0; i < N; i++) {
        output[i] = sin(input[i]) * cos(input[i]);
    }
    
    return 0;
}
"""

# Expected:
# #pragma omp parallel for private(i)

# Test Case 5: Nested Loops with Reduction
NESTED_REDUCTION = """
#include <stdio.h>
#define N 1000
#define M 1000

int main() {
    int i, j;
    double sum = 0.0;
    double matrix[N][M];
    
    // Initialize
    for (i = 0; i < N; i++) {
        for (j = 0; j < M; j++) {
            matrix[i][j] = i * j;
        }
    }
    
    // Sum all elements
    for (i = 0; i < N; i++) {
        for (j = 0; j < M; j++) {
            sum += matrix[i][j];
        }
    }
    
    printf("Sum: %f\\n", sum);
    return 0;
}
"""

# Expected:
# #pragma omp parallel for reduction(+:sum) private(i,j) collapse(2)

# Test Case 6: Multiple Independent Reductions
MULTIPLE_REDUCTIONS = """
#include <stdio.h>
#define N 1000000

int main() {
    int i;
    double sum = 0.0, product = 1.0;
    int count = 0;
    
    for (i = 0; i < N; i++) {
        sum += i;
        if (i % 2 == 0) {
            count++;
        }
    }
    
    printf("Sum: %f, Count: %d\\n", sum, count);
    return 0;
}
"""

# Expected:
# #pragma omp parallel for reduction(+:sum,count) private(i)

# Test Case 7: Array Initialization (Simple Parallelization)
ARRAY_INIT = """
#include <stdio.h>
#include <stdlib.h>
#define N 10000000

int main() {
    int i;
    double *arr = (double*)malloc(N * sizeof(double));
    
    for (i = 0; i < N; i++) {
        arr[i] = i * 2.5;
    }
    
    free(arr);
    return 0;
}
"""

# Expected:
# #pragma omp parallel for private(i)

# Test Case 8: Stencil Computation
STENCIL = """
#include <stdio.h>
#define N 1000

int main() {
    int i, j;
    double grid[N][N], new_grid[N][N];
    
    // Initialize
    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) {
            grid[i][j] = i + j;
        }
    }
    
    // 5-point stencil
    for (i = 1; i < N-1; i++) {
        for (j = 1; j < N-1; j++) {
            new_grid[i][j] = (grid[i-1][j] + grid[i+1][j] + 
                             grid[i][j-1] + grid[i][j+1]) / 4.0;
        }
    }
    
    return 0;
}
"""

# Expected:
# #pragma omp parallel for private(i,j) collapse(2)

# Test Case 9: Monte Carlo Simulation
MONTE_CARLO = """
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define N 10000000

int main() {
    int i;
    int inside = 0;
    double x, y;
    
    srand(time(NULL));
    
    for (i = 0; i < N; i++) {
        x = (double)rand() / RAND_MAX;
        y = (double)rand() / RAND_MAX;
        
        if (x*x + y*y <= 1.0) {
            inside++;
        }
    }
    
    double pi = 4.0 * inside / N;
    printf("Pi estimate: %f\\n", pi);
    
    return 0;
}
"""

# Expected:
# #pragma omp parallel for reduction(+:inside) private(i,x,y)
# Note: Need to handle random number generation properly

# Test Case 10: Small Loop (Should NOT parallelize due to overhead)
SMALL_LOOP = """
#include <stdio.h>

int main() {
    int i;
    int sum = 0;
    
    // Very small loop - overhead would exceed benefit
    for (i = 0; i < 10; i++) {
        sum += i;
    }
    
    printf("Sum: %d\\n", sum);
    return 0;
}
"""

# Expected: Should NOT be parallelized (overhead > benefit)


# Dictionary of all test cases
TEST_CASES = {
    "simple_reduction": {
        "code": SIMPLE_REDUCTION,
        "expected_parallelizable": True,
        "expected_pragmas": ["reduction(+:sum)"],
        "description": "Simple loop with reduction operation"
    },
    "matrix_multiply": {
        "code": MATRIX_MULTIPLY,
        "expected_parallelizable": True,
        "expected_pragmas": ["private", "collapse"],
        "description": "Matrix multiplication with nested loops"
    },
    "loop_dependency": {
        "code": LOOP_DEPENDENCY,
        "expected_parallelizable": False,
        "expected_pragmas": [],
        "description": "Loop with carried dependency - should not parallelize"
    },
    "independent_loops": {
        "code": INDEPENDENT_LOOPS,
        "expected_parallelizable": True,
        "expected_pragmas": ["private(i)"],
        "description": "Fully independent loop iterations"
    },
    "nested_reduction": {
        "code": NESTED_REDUCTION,
        "expected_parallelizable": True,
        "expected_pragmas": ["reduction(+:sum)", "collapse"],
        "description": "Nested loops with reduction"
    },
    "multiple_reductions": {
        "code": MULTIPLE_REDUCTIONS,
        "expected_parallelizable": True,
        "expected_pragmas": ["reduction(+:sum,count)"],
        "description": "Multiple reduction variables"
    },
    "array_init": {
        "code": ARRAY_INIT,
        "expected_parallelizable": True,
        "expected_pragmas": ["private(i)"],
        "description": "Simple array initialization"
    },
    "stencil": {
        "code": STENCIL,
        "expected_parallelizable": True,
        "expected_pragmas": ["private", "collapse"],
        "description": "5-point stencil computation"
    },
    "monte_carlo": {
        "code": MONTE_CARLO,
        "expected_parallelizable": True,
        "expected_pragmas": ["reduction(+:inside)", "private"],
        "description": "Monte Carlo simulation (pi estimation)"
    },
    "small_loop": {
        "code": SMALL_LOOP,
        "expected_parallelizable": False,
        "expected_pragmas": [],
        "description": "Small loop - overhead would exceed benefit"
    }
}


def run_test_suite():
    """
    Run all test cases through the parallelization workflow.
    This would require the Groq API key to be set.
    """
    print("=" * 80)
    print("Multi-Agent Parallelization Test Suite")
    print("=" * 80)
    
    for test_name, test_data in TEST_CASES.items():
        print(f"\n{test_name.upper()}")
        print("-" * 80)
        print(f"Description: {test_data['description']}")
        print(f"Expected parallelizable: {test_data['expected_parallelizable']}")
        print(f"Expected pragmas: {', '.join(test_data['expected_pragmas'])}")
        print("\nOriginal Code:")
        print(test_data['code'][:200] + "...")
        print()


if __name__ == "__main__":
    run_test_suite()
