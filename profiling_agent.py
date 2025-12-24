"""
Profiling Agent - Measures performance and identifies bottlenecks
"""

import subprocess
import tempfile
import os
import time
import re
from typing import Dict, List, Any, Tuple


class ProfilingAgent:
    """
    Profiles both original and parallelized code:
    - Measures execution time
    - Calculates speedup
    - Tests scalability with different thread counts
    - Identifies bottlenecks using profiling tools
    - Reports CPU utilization
    """
    
    def __init__(self, groq_client, model: str = "llama-3.3-70b-versatile"):
        self.groq_client = groq_client
        self.model = model
    
    def compile_with_profiling(
        self,
        code: str,
        output_path: str,
        use_openmp: bool = False,
        enable_gprof: bool = False
    ) -> Tuple[bool, str]:
        """Compile code with profiling flags - Windows compatible"""
        try:
            # Add .exe extension on Windows
            if os.name == 'nt' and not output_path.endswith('.exe'):
                output_path = output_path + '.exe'
            
            with tempfile.NamedTemporaryFile(mode='w', suffix='.c', delete=False, encoding='utf-8') as f:
                f.write(code)
                source_path = f.name
            
            compile_cmd = ["gcc", source_path, "-o", output_path, "-O2"]
            
            if use_openmp:
                compile_cmd.append("-fopenmp")
            
            if enable_gprof and os.name != 'nt':  # gprof not well supported on Windows
                compile_cmd.extend(["-pg", "-g"])
            
            # Add Windows-specific flags
            if os.name == 'nt':
                compile_cmd.append("-static")
            
            result = subprocess.run(
                compile_cmd,
                capture_output=True,
                text=True,
                timeout=30,
                shell=(os.name == 'nt')
            )
            
            try:
                os.unlink(source_path)
            except:
                pass
            
            return result.returncode == 0, result.stderr
            
        except Exception as e:
            return False, str(e)
    
    def measure_execution_time(
        self,
        executable_path: str,
        num_threads: int = None,
        iterations: int = 5
    ) -> Dict[str, float]:
        """
        Measure execution time over multiple iterations - Windows compatible.
        """
        # Add .exe extension on Windows
        if os.name == 'nt' and not executable_path.endswith('.exe'):
            executable_path = executable_path + '.exe'
        
        times = []
        
        for _ in range(iterations):
            try:
                env = os.environ.copy()
                if num_threads:
                    env['OMP_NUM_THREADS'] = str(num_threads)
                
                start_time = time.time()
                result = subprocess.run(
                    [executable_path],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    env=env,
                    shell=(os.name == 'nt')
                )
                end_time = time.time()
                
                if result.returncode == 0:
                    times.append(end_time - start_time)
                
            except subprocess.TimeoutExpired:
                return {"error": "Execution timed out"}
            except Exception as e:
                return {"error": str(e)}
        
        if not times:
            return {"error": "No successful executions"}
        
        return {
            "mean_time": sum(times) / len(times),
            "min_time": min(times),
            "max_time": max(times),
            "iterations": len(times)
        }
    
    def profile_scalability(
        self,
        executable_path: str,
        max_threads: int = 8
    ) -> Dict[str, Any]:
        """
        Test scalability by running with different thread counts.
        """
        thread_counts = [1, 2, 4, 8] if max_threads >= 8 else [1, 2, 4]
        thread_counts = [t for t in thread_counts if t <= max_threads]
        
        results = {}
        
        for num_threads in thread_counts:
            timing = self.measure_execution_time(executable_path, num_threads, iterations=3)
            if "error" not in timing:
                results[num_threads] = timing["mean_time"]
        
        if not results:
            return {"error": "No successful profiling runs"}
        
        # Calculate speedups relative to single thread
        baseline = results.get(1, results[min(results.keys())])
        speedups = {threads: baseline / time for threads, time in results.items()}
        
        # Calculate efficiency (speedup / num_threads)
        efficiencies = {threads: speedup / threads for threads, speedup in speedups.items()}
        
        return {
            "execution_times": results,
            "speedups": speedups,
            "efficiencies": efficiencies,
            "max_speedup": max(speedups.values()),
            "optimal_threads": max(speedups, key=speedups.get)
        }
    
    def compare_performance(
        self,
        original_code: str,
        parallelized_code: str
    ) -> Dict[str, Any]:
        """
        Compare performance between original and parallelized versions.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            original_exe = os.path.join(tmpdir, "original")
            parallel_exe = os.path.join(tmpdir, "parallel")
            
            # Compile both versions
            orig_compiled, orig_msg = self.compile_with_profiling(
                original_code, original_exe, use_openmp=False
            )
            
            par_compiled, par_msg = self.compile_with_profiling(
                parallelized_code, parallel_exe, use_openmp=True
            )
            
            if not orig_compiled or not par_compiled:
                return {
                    "error": "Compilation failed",
                    "original_compiled": orig_compiled,
                    "parallel_compiled": par_compiled,
                    "original_error": orig_msg if not orig_compiled else None,
                    "parallel_error": par_msg if not par_compiled else None
                }
            
            # Measure original execution time
            orig_timing = self.measure_execution_time(original_exe, num_threads=None, iterations=3)
            
            # Profile parallel version with different thread counts
            parallel_scalability = self.profile_scalability(parallel_exe, max_threads=8)
            
            if "error" in orig_timing or "error" in parallel_scalability:
                return {
                    "error": "Execution failed",
                    "original_timing": orig_timing,
                    "parallel_profiling": parallel_scalability
                }
            
            # Get best parallel time
            best_parallel_time = min(parallel_scalability["execution_times"].values())
            original_time = orig_timing["mean_time"]
            
            speedup = original_time / best_parallel_time
            
            return {
                "original_time": original_time,
                "best_parallel_time": best_parallel_time,
                "speedup": speedup,
                "scalability": parallel_scalability,
                "recommendation": self._generate_recommendation(speedup, parallel_scalability)
            }
    
    def _generate_recommendation(
        self,
        speedup: float,
        scalability: Dict[str, Any]
    ) -> str:
        """Generate performance recommendation"""
        if speedup < 1.1:
            return "Limited speedup - parallelization overhead may exceed benefits"
        elif speedup < 2.0:
            return "Moderate speedup achieved - consider further optimization"
        elif speedup < 4.0:
            return "Good speedup - parallelization effective"
        else:
            return "Excellent speedup - highly effective parallelization"
    
    def analyze_bottlenecks(self, code: str) -> Dict[str, Any]:
        """
        Use LLM to analyze potential bottlenecks in parallelized code.
        """
        system_prompt = """You are a performance optimization expert specializing in parallel code.
        Analyze OpenMP-parallelized C code for performance bottlenecks:
        1. Serial regions (Amdahl's law limitations)
        2. Load imbalance
        3. Synchronization overhead
        4. False sharing
        5. Memory bandwidth limitations
        6. Thread creation overhead
        
        Provide actionable recommendations for improvement."""
        
        user_prompt = f"""Analyze this parallelized C code for bottlenecks:

```c
{code}
```

Identify:
- Serial bottlenecks
- Synchronization overhead
- Load imbalance issues
- Memory access patterns
- Optimization opportunities

Return detailed JSON analysis with recommendations."""
        
        try:
            response = self.groq_client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.2,
                max_tokens=2000
            )
            
            result_text = response.choices[0].message.content
            
            # Extract JSON
            if "```json" in result_text:
                json_start = result_text.find("```json") + 7
                json_end = result_text.find("```", json_start)
                result_text = result_text[json_start:json_end].strip()
            elif "```" in result_text:
                json_start = result_text.find("```") + 3
                json_end = result_text.find("```", json_start)
                result_text = result_text[json_start:json_end].strip()
            
            import json
            analysis = json.loads(result_text)
            return analysis
            
        except Exception as e:
            return {
                "bottlenecks": [],
                "recommendations": ["Unable to perform bottleneck analysis"],
                "error": str(e)
            }
    
    def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute profiling task"""
        original_code = input_data.get("original_code", "")
        parallelized_code = input_data.get("parallelized_code", "")
        
        if not original_code or not parallelized_code:
            return {"error": "Missing code for profiling"}
        
        # Compare performance
        performance_results = self.compare_performance(original_code, parallelized_code)
        
        # Analyze bottlenecks
        bottleneck_analysis = self.analyze_bottlenecks(parallelized_code)
        
        return {
            "performance": performance_results,
            "bottlenecks": bottleneck_analysis,
            "profiling_complete": "error" not in performance_results
        }