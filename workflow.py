"""
Main Workflow Execution System
Coordinates all agents in the parallelization pipeline
"""

import json
from typing import Dict, Any, Optional
from orchestrator_agent import OrchestratorAgent, AgentType
from code_ingestion_agent import CodeIngestionAgent
from dependency_analysis_agent import DependencyAnalysisAgent
from parallelization_strategy_agent import ParallelizationStrategyAgent
from code_transformation_agent import CodeTransformationAgent
from validation_testing_agent import ValidationTestingAgent
from profiling_agent import ProfilingAgent


class ParallelizationWorkflow:
    """
    Main workflow class that orchestrates the entire parallelization process.
    """
    
    def __init__(self, groq_api_key: str, model: str = "llama-3.3-70b-versatile"):
        """Initialize workflow with Groq API key"""
        # Note: In actual implementation, groq_client would be created from groq package
        # For this demo, we pass it as parameter
        self.api_key = groq_api_key
        self.model = model
        self.groq_client = None  # Will be set externally
        
        # Initialize orchestrator
        self.orchestrator = OrchestratorAgent(groq_api_key, model)
        
        # Initialize agents (will be created when groq_client is available)
        self.code_ingestion = None
        self.dependency_analysis = None
        self.parallelization_strategy = None
        self.code_transformation = None
        self.validation_testing = None
        self.profiling = None
    
    def set_groq_client(self, groq_client):
        """Set Groq client and initialize all agents"""
        self.groq_client = groq_client
        self.code_ingestion = CodeIngestionAgent(groq_client, self.model)
        self.dependency_analysis = DependencyAnalysisAgent(groq_client, self.model)
        self.parallelization_strategy = ParallelizationStrategyAgent(groq_client, self.model)
        self.code_transformation = CodeTransformationAgent(groq_client, self.model)
        self.validation_testing = ValidationTestingAgent(groq_client, self.model)
        self.profiling = ProfilingAgent(groq_client, self.model)
    
    def execute_workflow(self, source_code: str) -> Dict[str, Any]:
        """
        Execute the complete parallelization workflow.
        
        Args:
            source_code: Original C source code to parallelize
            
        Returns:
            Dictionary containing workflow results, transformed code, and metrics
        """
        if not self.groq_client:
            return {"error": "Groq client not initialized. Call set_groq_client() first."}
        
        # Initialize workflow
        workflow_state = self.orchestrator.initialize_workflow(source_code)
        
        # Step 1: Code Ingestion
        print("Step 1: Analyzing code structure...")
        ingestion_result = self.code_ingestion.execute({"code": source_code})
        
        if "error" in ingestion_result:
            return {"error": f"Code ingestion failed: {ingestion_result['error']}"}
        
        workflow_state.loop_candidates = ingestion_result.get("loops", [])
        
        # Step 2: Dependency Analysis
        print("Step 2: Analyzing dependencies...")
        dependency_result = self.dependency_analysis.execute({
            "code": source_code,
            "loops": workflow_state.loop_candidates
        })
        
        if "error" in dependency_result:
            return {"error": f"Dependency analysis failed: {dependency_result['error']}"}
        
        workflow_state.dependency_info = dependency_result
        
        # Step 3: Parallelization Strategy
        print("Step 3: Determining parallelization strategy...")
        strategy_result = self.parallelization_strategy.execute({
            "loops": workflow_state.loop_candidates,
            "dependency_analyses": dependency_result.get("loop_analyses", []),
            "complexity_score": ingestion_result.get("complexity_score", 0)
        })
        
        if "error" in strategy_result:
            return {"error": f"Strategy planning failed: {strategy_result['error']}"}
        
        workflow_state.parallelization_decisions = strategy_result.get("decisions", [])
        
        # Step 4: Code Transformation
        print("Step 4: Transforming code with OpenMP pragmas...")
        transformation_result = self.code_transformation.execute({
            "code": source_code,
            "parallelization_decisions": workflow_state.parallelization_decisions
        })
        
        if "error" in transformation_result:
            return {"error": f"Code transformation failed: {transformation_result['error']}"}
        
        workflow_state.transformed_code = transformation_result.get("transformed_code", "")
        
        # Step 5: Validation & Testing
        print("Step 5: Validating transformed code...")
        validation_result = self.validation_testing.execute({
            "original_code": source_code,
            "transformed_code": workflow_state.transformed_code
        })
        
        # Store validation results but don't fail workflow if validation fails
        workflow_state.validation_results = validation_result
        
        # Check if validation actually ran or just failed due to missing GCC
        validation_status = validation_result.get("overall_status", "unknown")
        validation_details = validation_result.get("validation_results", {})
        
        orig_compiled = validation_details.get("original_compiled", False)
        trans_compiled = validation_details.get("transformed_compiled", False)
        
        if validation_status == "passed":
            print("    Validation: PASSED ✓")
        elif orig_compiled and trans_compiled:
            print("    Validation: Both versions compiled successfully")
            print("    Note: Test comparison might have failed, but compilation worked")
        else:
            print(f"    Validation: {validation_status}")
            if not orig_compiled:
                print("    Original code failed to compile")
            if not trans_compiled:
                print("    Transformed code failed to compile")
        
        # Step 6: Profiling (only if both versions compiled)
        if orig_compiled and trans_compiled:
            print("Step 6: Profiling performance...")
            try:
                profiling_result = self.profiling.execute({
                    "original_code": source_code,
                    "parallelized_code": workflow_state.transformed_code
                })
                
                workflow_state.profiling_results = profiling_result
                
                # Show quick summary
                if "performance" in profiling_result:
                    perf = profiling_result["performance"]
                    if "speedup" in perf and "error" not in perf:
                        print(f"    Measured speedup: {perf['speedup']:.2f}x")
                    elif "error" in perf:
                        print(f"    Profiling error: {perf['error'][:100]}")
                
            except Exception as e:
                print(f"    Profiling failed: {e}")
                workflow_state.profiling_results = {
                    "error": str(e),
                    "note": "Profiling encountered an exception"
                }
        else:
            if not (orig_compiled or trans_compiled):
                print("Step 6: Skipping profiling (GCC not available - install GCC to enable validation)")
            else:
                print("Step 6: Skipping profiling (validation compilation failed)")
            workflow_state.profiling_results = {
                "note": "Profiling skipped due to compilation issues",
                "recommendation": "Check compilation errors in validation results"
            }
        
        # Compile final results
        final_results = {
            "success": True,
            "original_code": source_code,
            "transformed_code": workflow_state.transformed_code,
            "ingestion": {
                "loops_found": len(workflow_state.loop_candidates),
                "complexity_score": ingestion_result.get("complexity_score", 0),
                "loops": ingestion_result.get("loops", [])
            },
            "dependency_analysis": {
                "parallelizable_loops": dependency_result.get("parallelizable_loops", 0),
                "summary": dependency_result.get("summary", {})
            },
            "strategy": {
                "loops_to_parallelize": strategy_result.get("loops_to_parallelize", 0),
                "decisions": strategy_result.get("decisions", []),
                "summary": strategy_result.get("summary", {})
            },
            "transformation": {
                "transformations_applied": transformation_result.get("transformations_applied", 0),
                "notes": transformation_result.get("notes", "")
            },
            "validation": validation_result,
            "profiling": workflow_state.profiling_results
        }
        
        return final_results
    
    def get_workflow_summary(self, results: Dict[str, Any]) -> str:
        """Generate a human-readable summary of workflow results"""
        if not results.get("success"):
            return f"Workflow failed: {results.get('error', 'Unknown error')}"
        
        summary_parts = []
        
        # Code Analysis Summary
        loops_found = results["ingestion"]["loops_found"]
        summary_parts.append(f"[+] Found {loops_found} loop(s) in the code")
        
        # Parallelization Summary - show actual transformations
        transformations_applied = results["transformation"]["transformations_applied"]
        
        # Count actual pragmas in transformed code
        transformed_code = results.get("transformed_code", "")
        pragma_count = transformed_code.count("#pragma omp")
        
        if pragma_count > 0:
            summary_parts.append(f"[+] Successfully parallelized {pragma_count} loop(s)")
            summary_parts.append(f"    OpenMP pragmas inserted: {pragma_count}")
        else:
            parallelizable = results["dependency_analysis"]["parallelizable_loops"]
            to_parallelize = results["strategy"]["loops_to_parallelize"]
            summary_parts.append(f"[+] {parallelizable} loop(s) identified as parallelizable")
            summary_parts.append(f"[+] Applied parallelization to {to_parallelize} loop(s)")
        
        # Validation Summary
        validation_status = results["validation"]["overall_status"]
        orig_compiled = results["validation"].get("validation_results", {}).get("original_compiled", False)
        trans_compiled = results["validation"].get("validation_results", {}).get("transformed_compiled", False)
        
        if orig_compiled and trans_compiled:
            summary_parts.append(f"[+] Validation: {validation_status} (both versions compiled and ran)")
        else:
            summary_parts.append(f"[+] Validation: {validation_status}")
            if not orig_compiled:
                summary_parts.append(f"    (original code failed to compile)")
            if not trans_compiled:
                summary_parts.append(f"    (transformed code failed to compile)")
        
        # Performance Summary
        if "performance" in results["profiling"] and "error" not in results["profiling"]["performance"]:
            speedup = results["profiling"]["performance"].get("speedup", 1.0)
            summary_parts.append(f"[+] Achieved speedup: {speedup:.2f}x")
            
            optimal_threads = results["profiling"]["performance"]["scalability"].get("optimal_threads", "N/A")
            summary_parts.append(f"[+] Optimal thread count: {optimal_threads}")
        
        return "\n".join(summary_parts)


def main():
    """Example usage of the parallelization workflow"""
    
    # Example C code to parallelize
    example_code = """
#include <stdio.h>
#include <stdlib.h>

#define N 1000000

int main() {
    int i;
    double sum = 0.0;
    double *array = (double*)malloc(N * sizeof(double));
    
    // Initialize array
    for (i = 0; i < N; i++) {
        array[i] = i * 0.5;
    }
    
    // Compute sum (reduction opportunity)
    for (i = 0; i < N; i++) {
        sum += array[i];
    }
    
    printf("Sum: %f\\n", sum);
    
    free(array);
    return 0;
}
    """
    
    # Note: In actual use, you would provide your Groq API key
    api_key = "your-groq-api-key-here"
    
    workflow = ParallelizationWorkflow(api_key)
    
    print("Starting automatic parallelization workflow...")
    print("=" * 60)
    
    results = workflow.execute_workflow(example_code)
    
    if results.get("success"):
        print("\n" + "=" * 60)
        print("WORKFLOW COMPLETED SUCCESSFULLY")
        print("=" * 60)
        print("\n" + workflow.get_workflow_summary(results))
        
        print("\n" + "=" * 60)
        print("TRANSFORMED CODE:")
        print("=" * 60)
        print(results["transformed_code"])
    else:
        print(f"\nWorkflow failed: {results.get('error')}")


if __name__ == "__main__":
    main()