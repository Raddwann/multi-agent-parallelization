"""
Final Comprehensive Test - Complete Workflow Verification
Shows detailed progress and results
"""

import sys
import io
import os

# Fix Windows encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from groq import Groq
from workflow import ParallelizationWorkflow

def print_section(title):
    """Print a formatted section header"""
    print("\n" + "="*70)
    print(f" {title}")
    print("="*70)

def test_system_requirements():
    """Test all system requirements"""
    print_section("SYSTEM REQUIREMENTS CHECK")
    
    import subprocess
    all_ok = True
    
    # Check Python
    print(f"[+] Python {sys.version.split()[0]}")
    
    # Check GCC
    try:
        result = subprocess.run(['gcc', '--version'], 
                              capture_output=True, text=True, shell=True, timeout=5)
        if result.returncode == 0:
            version = result.stdout.split('\n')[0]
            print(f"[+] GCC: {version}")
        else:
            print("[!] GCC: Not found")
            all_ok = False
    except:
        print("[!] GCC: Not found")
        all_ok = False
    
    # Check OpenMP
    try:
        result = subprocess.run(['gcc', '-fopenmp', '--version'],
                              capture_output=True, text=True, shell=True, timeout=5)
        if result.returncode == 0:
            print("[+] OpenMP: Available")
        else:
            print("[!] OpenMP: Not available")
            all_ok = False
    except:
        print("[!] OpenMP: Not available")
        all_ok = False
    
    # Check Groq package
    try:
        import groq
        print("[+] Groq package: Installed")
    except:
        print("[!] Groq package: Not installed")
        all_ok = False
    
    return all_ok

def run_simple_test():
    """Run a simple test case"""
    print_section("SIMPLE TEST CASE")
    
    code = """
#include <stdio.h>

int main() {
    int i, sum = 0;
    
    for (i = 0; i < 100; i++) {
        sum += i;
    }
    
    printf("Sum: %d\\n", sum);
    return 0;
}
"""
    
    print("Test code: Simple sum loop")
    print("Expected: Should parallelize with reduction")
    
    api_key = os.environ.get('GROQ_API_KEY')
    if not api_key:
        api_key = input("\nEnter Groq API key: ").strip()
    
    try:
        workflow = ParallelizationWorkflow(api_key)
        workflow.set_groq_client(Groq(api_key=api_key))
        
        print("\nRunning workflow...")
        results = workflow.execute_workflow(code)
        
        if results.get("success"):
            print("\n[SUCCESS] Workflow completed")
            
            # Check what happened
            transformed = results["transformed_code"]
            pragma_count = transformed.count("#pragma omp")
            
            print(f"\nResults:")
            print(f"  - Loops found: {results['ingestion']['loops_found']}")
            print(f"  - OpenMP pragmas added: {pragma_count}")
            print(f"  - Validation: {results['validation']['overall_status']}")
            
            # Show the key transformation
            if "#pragma omp" in transformed:
                print("\nKey transformation:")
                lines = transformed.split('\n')
                for i, line in enumerate(lines):
                    if '#pragma omp' in line:
                        print(f"  {line.strip()}")
                        if i+1 < len(lines):
                            print(f"  {lines[i+1].strip()}")
            
            # Show profiling results
            if "performance" in results["profiling"]:
                perf = results["profiling"]["performance"]
                
                if "error" not in perf and "speedup" in perf:
                    print(f"\n🚀 PERFORMANCE:")
                    print(f"  - Speedup: {perf['speedup']:.2f}x")
                    print(f"  - Original: {perf.get('original_time', 0):.4f}s")
                    print(f"  - Parallel: {perf.get('best_parallel_time', 0):.4f}s")
            
            return True
        else:
            print(f"\n[FAILED] {results.get('error')}")
            return False
            
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
        return False

def run_matrix_test():
    """Run matrix multiplication test"""
    print_section("MATRIX MULTIPLICATION TEST")
    
    code = """
#include <stdio.h>
#define N 1000

int main() {
    int i, j, k;
    double A[N][N], B[N][N], C[N][N];
    
    // Initialize
    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) {
            A[i][j] = i + j;
            B[i][j] = i - j;
            C[i][j] = 0.0;
        }
    }
    
    // Matrix multiply
    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) {
            for (k = 0; k < N; k++) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
    
    printf("Done\\n");
    return 0;
}
"""
    
    print("Test code: Matrix multiplication")
    print("Expected: Should parallelize outer loop")
    
    api_key = os.environ.get('GROQ_API_KEY')
    if not api_key:
        print("[SKIP] No API key")
        return False
    
    try:
        workflow = ParallelizationWorkflow(api_key)
        workflow.set_groq_client(Groq(api_key=api_key))
        
        print("\nRunning workflow...")
        results = workflow.execute_workflow(code)
        
        if results.get("success"):
            print("\n[SUCCESS] Workflow completed")
            
            transformed = results["transformed_code"]
            pragma_count = transformed.count("#pragma omp")
            
            print(f"\nResults:")
            print(f"  - Loops found: {results['ingestion']['loops_found']}")
            print(f"  - OpenMP pragmas added: {pragma_count}")
            print(f"  - Validation: {results['validation']['overall_status']}")
            
            # Check validation details
            validation = results['validation'].get('validation_results', {})
            print(f"  - Original compiled: {validation.get('original_compiled', 'N/A')}")
            print(f"  - Transformed compiled: {validation.get('transformed_compiled', 'N/A')}")
            
            # Show transformations
            if "#pragma omp" in transformed:
                print("\nParallelization applied:")
                lines = transformed.split('\n')
                for i, line in enumerate(lines):
                    if '#pragma omp' in line:
                        context_start = max(0, i-1)
                        context_end = min(len(lines), i+3)
                        print("  ...")
                        for j in range(context_start, context_end):
                            print(f"  {lines[j]}")
                        print()
            
            # Show performance if available
            print("\n--- Profiling Results Debug ---")
            print(f"Profiling keys: {results['profiling'].keys()}")
            
            if "performance" in results["profiling"]:
                perf = results["profiling"]["performance"]
                print(f"Performance keys: {perf.keys()}")
                
                if "error" in perf:
                    print(f"\nPerformance Error: {perf['error']}")
                elif "speedup" in perf:
                    print(f"\n🚀 PERFORMANCE RESULTS:")
                    print(f"  - Original time: {perf.get('original_time', 'N/A'):.4f}s")
                    print(f"  - Best parallel time: {perf.get('best_parallel_time', 'N/A'):.4f}s")
                    print(f"  - Speedup: {perf['speedup']:.2f}x")
                    
                    if 'scalability' in perf:
                        print(f"  - Optimal threads: {perf['scalability'].get('optimal_threads', 'N/A')}")
                        
                        print("\n  Scalability by thread count:")
                        for threads in sorted(perf['scalability']['execution_times'].keys()):
                            time_val = perf['scalability']['execution_times'][threads]
                            speedup_val = perf['scalability']['speedups'][threads]
                            efficiency = perf['scalability']['efficiencies'][threads]
                            print(f"    {threads} threads: {time_val:.4f}s → {speedup_val:.2f}x speedup ({efficiency:.1%} efficiency)")
                else:
                    print("\nPerformance data incomplete:")
                    for key, value in perf.items():
                        print(f"  {key}: {value}")
            else:
                print("\nNo performance data available")
                if "note" in results["profiling"]:
                    print(f"Note: {results['profiling']['note']}")
                if "error" in results["profiling"]:
                    print(f"Error: {results['profiling']['error']}")
            print("--- End Debug ---\n")
            
            # Save output
            output_file = "matrix_parallel.c"
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(transformed)
            print(f"\n[+] Saved to: {output_file}")
            
            return True
        else:
            print(f"\n[FAILED] {results.get('error')}")
            return False
            
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("="*70)
    print("  MULTI-AGENT PARALLELIZATION SYSTEM - FINAL TEST")
    print("="*70)
    
    # Test 1: System requirements
    if not test_system_requirements():
        print("\n[WARNING] Some system requirements are missing")
        print("The workflow may still work, but validation/profiling will be limited")
        response = input("\nContinue anyway? (y/n): ")
        if response.lower() != 'y':
            return
    
    # Test 2: Simple test
    simple_ok = run_simple_test()
    
    # Test 3: Matrix test
    matrix_ok = run_matrix_test()
    
    # Summary
    print_section("FINAL SUMMARY")
    
    if simple_ok and matrix_ok:
        print("[SUCCESS] All tests passed! ✓")
        print("\nThe system is working correctly:")
        print("  ✓ Code analysis working")
        print("  ✓ Parallelization working")
        print("  ✓ Code transformation working")
        print("  ✓ Validation working")
        print("  ✓ Performance profiling working")
        
        print("\nYou can now:")
        print("  1. Use the system for your own C code")
        print("  2. Compile the generated parallel code with:")
        print("     gcc -fopenmp -O2 <file>.c -o <output>")
        print("  3. Test with different thread counts:")
        print("     set OMP_NUM_THREADS=4 && <output>.exe")
        
    elif simple_ok or matrix_ok:
        print("[PARTIAL SUCCESS] Some tests passed")
        print("\nThe system is working, but there may be issues with:")
        if not simple_ok:
            print("  - Simple test case")
        if not matrix_ok:
            print("  - Matrix multiplication test")
        
    else:
        print("[FAILED] Tests did not pass")
        print("\nTroubleshooting:")
        print("  1. Check your Groq API key")
        print("  2. Verify GCC installation")
        print("  3. Check error messages above")

if __name__ == "__main__":
    main()