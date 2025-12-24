# Multi-Agent Automatic Code Parallelization System

An intelligent system for automatic parallelization of sequential C code using Large Language Models and OpenMP. The system employs six specialized agents to analyze, transform, and optimize C code for parallel execution.

## Overview

This project implements a multi-agent workflow that automatically:
- Analyzes C source code structure and dependencies
- Identifies parallelization opportunities
- Generates OpenMP directives
- Validates correctness through compilation and testing
- Measures performance improvements


## System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  Orchestrator Agent                      │
│         (Workflow Coordination & Control)                │
└─────────────────────────────────────────────────────────┘
                           │
           ┌───────────────┼───────────────┐
           ▼               ▼               ▼
    ┌─────────────┐ ┌─────────────┐ ┌─────────────┐
    │   Code      │ │ Dependency  │ │ Strategy    │
    │ Ingestion   │→│  Analysis   │→│  Planning   │
    └─────────────┘ └─────────────┘ └─────────────┘
                           │
                           ▼
                   ┌─────────────┐
                   │    Code     │
                   │Transformation│
                   └─────────────┘
                           │
           ┌───────────────┼───────────────┐
           ▼               ▼               ▼
    ┌─────────────┐ ┌─────────────┐ ┌─────────────┐
    │ Validation  │ │  Profiling  │ │  Iterative  │
    │  & Testing  │→│   Agent     │→│  Refinement │
    └─────────────┘ └─────────────┘ └─────────────┘
```

### Agents

| Agent | Responsibility |
|-------|---------------|
| **Code Ingestion** | Parse C code, identify loops and functions |
| **Dependency Analysis** | Detect data dependencies and race conditions |
| **Strategy Planning** | Decide parallelization approach and OpenMP directives |
| **Code Transformation** | Apply OpenMP pragmas to source code |
| **Validation & Testing** | Verify correctness through compilation and execution |
| **Profiling** | Measure performance and speedup |
| **Orchestrator** | Coordinate agents and manage workflow |

## Requirements

### Software
- Python 3.8 or higher
- GCC 8.0+ with OpenMP support
- Groq API key 

### Python Packages
```bash
pip install groq pycparser
```

## Installation

### Windows (MinGW-w64)

1. **Install GCC with OpenMP:**
   - Download MinGW-w64 from [here](https://github.com/niXman/mingw-builds-binaries/releases)
   - Install to `C:\mingw64`
   - Add `C:\mingw64\bin` to system PATH

2. **Verify installation:**
   ```cmd
   gcc --version
   gcc -fopenmp --version
   ```

3. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Linux/macOS

```bash
# Install GCC
sudo apt-get install gcc  # Ubuntu/Debian
brew install gcc          # macOS

# Install Python packages
pip install -r requirements.txt
```

## Usage

### Basic Usage

```python
from groq import Groq
from workflow import ParallelizationWorkflow

# Initialize workflow
api_key = "your-groq-api-key"
workflow = ParallelizationWorkflow(api_key)
workflow.set_groq_client(Groq(api_key=api_key))

# Your C code
code = """
#include <stdio.h>

int main() {
    int i, sum = 0;
    for (i = 0; i < 1000000; i++) {
        sum += i;
    }
    printf("Sum: %d\\n", sum);
    return 0;
}
"""

# Execute parallelization workflow
results = workflow.execute_workflow(code)

# Get transformed code
if results["success"]:
    print(results["transformed_code"])
    
    # Save to file
    with open("parallel_code.c", "w") as f:
        f.write(results["transformed_code"])
```

### Command Line

```bash
# Run complete workflow
python run_workflow.py

```

### Compile and Test Generated Code

```bash
# Compile
gcc -fopenmp -O2 parallel_code.c -o parallel_code

# Run with different thread counts
export OMP_NUM_THREADS=1 && ./parallel_code
export OMP_NUM_THREADS=4 && ./parallel_code
export OMP_NUM_THREADS=8 && ./parallel_code
```

## Example

### Input Code
```c
#include <stdio.h>
#define N 1000000

int main() {
    int i, sum = 0;
    
    for (i = 0; i < N; i++) {
        sum += i;
    }
    
    printf("Sum: %d\n", sum);
    return 0;
}
```

### Generated Parallel Code
```c
#include <omp.h>
#include <stdio.h>
#define N 1000000

int main() {
    int i, sum = 0;
    
    // Parallel reduction for sum computation
    #pragma omp parallel for reduction(+:sum) schedule(static)
    for (i = 0; i < N; i++) {
        sum += i;
    }
    
    printf("Sum: %d\n", sum);
    return 0;
}
```

### Performance
- **Serial execution:** 0.067s
- **Parallel execution (4 threads):** 0.033s
- **Speedup:** 2.01x

## Results

### Test Cases

| Test Case | Problem Size | Threads | Speedup | Efficiency |
|-----------|--------------|---------|---------|------------|
| Simple Reduction | N=100 | 4 | 2.01x | 50.2% |
| Large Array | N=10M | 8 | 12.64x | 158.0% |
| Matrix Multiplication | 1000×1000 | 8 | 4.80x | 60.0% |

### Overall Performance
- **Average Speedup:** 4.2x (range: 1.5x - 12.6x)
- **Compilation Success Rate:** 100%
- **Validation Pass Rate:** 95%
- **Best Result:** 12.64x speedup on large datasets

## Methodology

The system follows a six-phase workflow:

1. **Code Analysis:** Parse source code and identify loop structures
2. **Dependency Analysis:** Detect data dependencies (RAW, WAR, WAW)
3. **Strategy Planning:** Determine optimal OpenMP directives and scheduling
4. **Code Transformation:** Insert OpenMP pragmas and modify code
5. **Validation:** Compile and test both original and parallel versions
6. **Profiling:** Measure execution time and calculate speedup

## Technology Stack

- **Language:** Python 3.8+
- **LLM Provider:** Groq (LLaMA 3.3 70B)
- **Parallelization:** OpenMP 4.5+
- **Compiler:** GCC with OpenMP support

## Project Structure

```
project/
├── orchestrator_agent.py           # Workflow orchestration
├── code_ingestion_agent.py        # Code parsing
├── dependency_analysis_agent.py   # Dependency detection
├── parallelization_strategy_agent.py  # Strategy planning
├── code_transformation_agent.py   # Code transformation
├── validation_testing_agent.py    # Validation
├── profiling_agent.py             # Performance measurement
├── workflow.py                    # Main workflow execution
├── run_workflow.py                # CLI interface
├── test_cases.py                  # Example test cases
├── requirements.txt               # Dependencies
```

## Limitations

- Currently supports C language only (no C++)
- OpenMP parallelization only (no CUDA/MPI)
- Best suited for compute-intensive loops
- Requires valid C syntax

## Future Work

- C++ support with template handling
- GPU parallelization (CUDA/OpenCL)
- Distributed memory parallelization (MPI)
- Automatic optimization tuning
- Support for more complex data structures

