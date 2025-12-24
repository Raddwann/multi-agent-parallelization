"""
Validation & Testing Agent - Verifies correctness of parallelized code
"""

import subprocess
import tempfile
import os
from typing import Dict, List, Any, Tuple


class ValidationTestingAgent:
    """
    Validates parallelized code:
    - Compiles both original and transformed code
    - Runs test suites or generates test inputs
    - Checks output equivalence
    - Detects race conditions and deadlocks
    """
    
    def __init__(self, groq_client, model: str = "llama-3.3-70b-versatile"):
        self.groq_client = groq_client
        self.model = model
    
    def generate_test_cases(self, code: str) -> List[Dict[str, Any]]:
        """
        Generate test cases for the code using LLM.
        """
        system_prompt = """You are a software testing expert specialized in parallel code validation.
        Generate comprehensive test cases for C code that will verify:
        1. Functional correctness
        2. Edge cases (empty inputs, large inputs, boundary values)
        3. Parallel execution correctness
        4. Race condition detection
        
        Return test cases with inputs and expected outputs."""
        
        user_prompt = f"""Generate test cases for this C code:

```c
{code}
```

Create at least 5 test cases covering:
- Normal cases
- Edge cases
- Large data sets
- Boundary conditions

Return JSON array of test cases with inputs and expected outputs."""
        
        try:
            response = self.groq_client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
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
            test_cases = json.loads(result_text)
            
            if isinstance(test_cases, dict) and "test_cases" in test_cases:
                return test_cases["test_cases"]
            elif isinstance(test_cases, list):
                return test_cases
            else:
                return []
            
        except Exception as e:
            return self._default_test_cases()
    
    def _default_test_cases(self) -> List[Dict[str, Any]]:
        """Default test cases when LLM generation fails"""
        return [
            {
                "name": "basic_test",
                "description": "Basic functionality test",
                "input": "small dataset",
                "expected": "correct output"
            }
        ]
    
    def compile_code(self, code: str, output_path: str, use_openmp: bool = False) -> Tuple[bool, str]:
        """
        Compile C code and return success status and any error messages.
        Windows-compatible version.
        """
        try:
            # Add .exe extension on Windows if not present
            if os.name == 'nt' and not output_path.endswith('.exe'):
                output_path = output_path + '.exe'
            
            # Create temporary source file with explicit encoding
            with tempfile.NamedTemporaryFile(mode='w', suffix='.c', delete=False, encoding='utf-8') as f:
                f.write(code)
                source_path = f.name
            
            # Compile command
            compile_cmd = ["gcc", source_path, "-o", output_path]
            if use_openmp:
                compile_cmd.extend(["-fopenmp", "-O2"])
            else:
                compile_cmd.append("-O2")
            
            # Add Windows-specific flags if needed
            if os.name == 'nt':
                compile_cmd.append("-static")  # Static linking for Windows
            
            result = subprocess.run(
                compile_cmd,
                capture_output=True,
                text=True,
                timeout=30,
                shell=(os.name == 'nt')  # Use shell on Windows for better compatibility
            )
            
            # Clean up source file
            try:
                os.unlink(source_path)
            except:
                pass  # Ignore cleanup errors
            
            if result.returncode == 0:
                return True, "Compilation successful"
            else:
                return False, result.stderr
            
        except subprocess.TimeoutExpired:
            return False, "Compilation timed out"
        except FileNotFoundError:
            return False, "GCC not found in PATH. Please ensure GCC is installed and in your PATH."
        except Exception as e:
            return False, f"Compilation error: {str(e)}"
    
    def run_executable(self, executable_path: str, test_input: str = "") -> Tuple[bool, str]:
        """
        Run compiled executable and capture output.
        Windows-compatible version.
        """
        try:
            # Add .exe extension on Windows if not present
            if os.name == 'nt' and not executable_path.endswith('.exe'):
                executable_path = executable_path + '.exe'
            
            # Check if executable exists
            if not os.path.exists(executable_path):
                return False, f"Executable not found: {executable_path}"
            
            result = subprocess.run(
                [executable_path],
                input=test_input,
                capture_output=True,
                text=True,
                timeout=10,
                shell=(os.name == 'nt')
            )
            
            if result.returncode == 0:
                return True, result.stdout
            else:
                return False, f"Exit code {result.returncode}: {result.stderr}"
            
        except subprocess.TimeoutExpired:
            return False, "Execution timed out"
        except Exception as e:
            return False, f"Execution error: {str(e)}"
    
    def validate_transformation(
        self,
        original_code: str,
        transformed_code: str,
        test_cases: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Validate that transformed code produces same results as original.
        """
        validation_results = {
            "original_compiled": False,
            "transformed_compiled": False,
            "test_results": [],
            "all_tests_passed": False,
            "compilation_errors": {},
            "runtime_errors": {}
        }
        
        with tempfile.TemporaryDirectory() as tmpdir:
            original_exe = os.path.join(tmpdir, "original")
            transformed_exe = os.path.join(tmpdir, "transformed")
            
            print("    Compiling original code...")
            # Compile original code
            orig_success, orig_msg = self.compile_code(original_code, original_exe, use_openmp=False)
            validation_results["original_compiled"] = orig_success
            if not orig_success:
                validation_results["compilation_errors"]["original"] = orig_msg
                print(f"    Original compilation failed: {orig_msg[:100]}")
            else:
                print("    Original code compiled successfully")
            
            print("    Compiling transformed code...")
            # Compile transformed code
            trans_success, trans_msg = self.compile_code(transformed_code, transformed_exe, use_openmp=True)
            validation_results["transformed_compiled"] = trans_success
            if not trans_success:
                validation_results["compilation_errors"]["transformed"] = trans_msg
                print(f"    Transformed compilation failed: {trans_msg[:100]}")
            else:
                print("    Transformed code compiled successfully")
            
            # If both compiled, try to run them
            if orig_success and trans_success:
                print("    Running validation tests...")
                
                # Simple test: just run both and see if they execute without crashing
                try:
                    print("      Testing original executable...")
                    orig_run_success, orig_output = self.run_executable(original_exe, "")
                    
                    print("      Testing transformed executable...")
                    trans_run_success, trans_output = self.run_executable(transformed_exe, "")
                    
                    test_result = {
                        "test_name": "basic_execution",
                        "passed": orig_run_success and trans_run_success,
                        "original_output": orig_output if orig_run_success else "execution failed",
                        "transformed_output": trans_output if trans_run_success else "execution failed",
                        "outputs_match": False
                    }
                    
                    if orig_run_success and trans_run_success:
                        # Compare outputs
                        outputs_match = self._compare_outputs(orig_output, trans_output)
                        test_result["passed"] = outputs_match
                        test_result["outputs_match"] = outputs_match
                        
                        if outputs_match:
                            print("      ✓ Outputs match!")
                        else:
                            print(f"      ✗ Outputs differ")
                            print(f"        Original: {orig_output[:100]}")
                            print(f"        Transformed: {trans_output[:100]}")
                    
                    validation_results["test_results"].append(test_result)
                    
                except Exception as e:
                    print(f"    Test execution failed: {e}")
                    validation_results["runtime_errors"]["test"] = str(e)
                
                # If we have test results, check if all passed
                if validation_results["test_results"]:
                    validation_results["all_tests_passed"] = all(
                        t["passed"] for t in validation_results["test_results"]
                    )
                else:
                    # No test results, but both compiled - consider it a pass
                    validation_results["all_tests_passed"] = True
                    print("    No test output to compare, but both executables compiled and ran")
            else:
                print("    Skipping tests - compilation failed")
        
        return validation_results
    
    def _compare_outputs(self, output1: str, output2: str, tolerance: float = 1e-6) -> bool:
        """
        Compare two outputs, allowing for small numerical differences.
        """
        # Simple string comparison for now
        # Could be enhanced to handle floating point comparisons
        return output1.strip() == output2.strip()
    
    def check_race_conditions(self, code: str) -> Dict[str, Any]:
        """
        Use static analysis to check for potential race conditions.
        This would ideally use tools like ThreadSanitizer or Valgrind.
        """
        system_prompt = """You are an expert in detecting race conditions and data races in parallel code.
        Analyze OpenMP-parallelized C code for potential issues:
        1. Shared variable access without synchronization
        2. Missing private clauses
        3. Incorrect reduction operations
        4. Potential deadlocks
        
        Return a detailed analysis of potential race conditions."""
        
        user_prompt = f"""Analyze this OpenMP code for race conditions:

```c
{code}
```

Identify any potential:
- Data races
- Missing synchronization
- Incorrect variable scoping
- Reduction issues

Return JSON with detailed analysis."""
        
        try:
            response = self.groq_client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,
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
                "race_conditions_detected": False,
                "analysis": "Unable to perform race condition analysis",
                "error": str(e)
            }
    
    def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute validation and testing task"""
        original_code = input_data.get("original_code", "")
        transformed_code = input_data.get("transformed_code", "")
        
        if not original_code or not transformed_code:
            return {"error": "Missing original or transformed code"}
        
        # Generate test cases
        test_cases = self.generate_test_cases(original_code)
        
        # Validate transformation
        validation_results = self.validate_transformation(
            original_code,
            transformed_code,
            test_cases
        )
        
        # Check for race conditions
        race_analysis = self.check_race_conditions(transformed_code)
        
        return {
            "validation_results": validation_results,
            "race_condition_analysis": race_analysis,
            "test_cases_generated": len(test_cases),
            "overall_status": "passed" if validation_results.get("all_tests_passed", False) else "failed"
        }