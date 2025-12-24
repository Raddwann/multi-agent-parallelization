"""
Orchestrator Agent - Coordinates the multi-agent workflow for automatic C code parallelization
"""

import json
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from enum import Enum


class AgentType(Enum):
    CODE_INGESTION = "code_ingestion"
    DEPENDENCY_ANALYSIS = "dependency_analysis"
    PARALLELIZATION_STRATEGY = "parallelization_strategy"
    CODE_TRANSFORMATION = "code_transformation"
    VALIDATION_TESTING = "validation_testing"
    PROFILING = "profiling"


@dataclass
class AgentTask:
    agent_type: AgentType
    input_data: Dict[str, Any]
    status: str = "pending"  # pending, in_progress, completed, failed
    output_data: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None


@dataclass
class WorkflowState:
    original_code: str
    current_code: str
    loop_candidates: List[Dict[str, Any]]
    dependency_info: Dict[str, Any]
    parallelization_decisions: List[Dict[str, Any]]
    transformed_code: str
    validation_results: Dict[str, Any]
    profiling_results: Dict[str, Any]
    iteration_count: int = 0
    max_iterations: int = 3
    speedup_threshold: float = 1.1  # Minimum 10% improvement


class OrchestratorAgent:
    """
    Orchestrates the multi-agent workflow for automatic parallelization.
    Coordinates agents, manages state, and makes iterative refinement decisions.
    """
    
    def __init__(self, groq_api_key: str, model: str = "llama-3.3-70b-versatile"):
        self.api_key = groq_api_key
        self.model = model
        self.workflow_state = None
        self.task_queue: List[AgentTask] = []
        self.completed_tasks: List[AgentTask] = []
        
    def initialize_workflow(self, source_code: str) -> WorkflowState:
        """Initialize the workflow with source code"""
        self.workflow_state = WorkflowState(
            original_code=source_code,
            current_code=source_code,
            loop_candidates=[],
            dependency_info={},
            parallelization_decisions=[],
            transformed_code="",
            validation_results={},
            profiling_results={}
        )
        return self.workflow_state
    
    def create_agent_pipeline(self) -> List[AgentTask]:
        """Create the sequential pipeline of agent tasks"""
        tasks = [
            AgentTask(
                agent_type=AgentType.CODE_INGESTION,
                input_data={"code": self.workflow_state.current_code}
            ),
            AgentTask(
                agent_type=AgentType.DEPENDENCY_ANALYSIS,
                input_data={}  # Will be populated from previous task
            ),
            AgentTask(
                agent_type=AgentType.PARALLELIZATION_STRATEGY,
                input_data={}
            ),
            AgentTask(
                agent_type=AgentType.CODE_TRANSFORMATION,
                input_data={}
            ),
            AgentTask(
                agent_type=AgentType.VALIDATION_TESTING,
                input_data={}
            ),
            AgentTask(
                agent_type=AgentType.PROFILING,
                input_data={}
            )
        ]
        return tasks
    
    def should_continue_iteration(self) -> bool:
        """Decide whether to continue iterating based on profiling results"""
        if self.workflow_state.iteration_count >= self.workflow_state.max_iterations:
            return False
        
        if not self.workflow_state.profiling_results:
            return True
        
        speedup = self.workflow_state.profiling_results.get("speedup", 1.0)
        if speedup < self.workflow_state.speedup_threshold:
            return False
        
        return True
    
    def orchestrate(self) -> Dict[str, Any]:
        """
        Main orchestration method that coordinates the entire workflow.
        Returns a summary of the workflow execution.
        """
        workflow_summary = {
            "iterations": [],
            "final_code": "",
            "total_speedup": 1.0,
            "recommendations": []
        }
        
        while self.should_continue_iteration():
            self.workflow_state.iteration_count += 1
            iteration_summary = {
                "iteration": self.workflow_state.iteration_count,
                "tasks_completed": [],
                "speedup": 1.0
            }
            
            # Create and execute agent pipeline
            self.task_queue = self.create_agent_pipeline()
            
            for task in self.task_queue:
                task.status = "in_progress"
                # Task execution will be handled by individual agents
                iteration_summary["tasks_completed"].append(task.agent_type.value)
            
            if self.workflow_state.profiling_results:
                iteration_summary["speedup"] = self.workflow_state.profiling_results.get("speedup", 1.0)
            
            workflow_summary["iterations"].append(iteration_summary)
        
        workflow_summary["final_code"] = self.workflow_state.transformed_code
        workflow_summary["total_speedup"] = self.workflow_state.profiling_results.get("speedup", 1.0)
        
        return workflow_summary
    
    def get_state(self) -> Dict[str, Any]:
        """Get current workflow state as dictionary"""
        if self.workflow_state:
            return {
                "iteration_count": self.workflow_state.iteration_count,
                "loop_candidates": len(self.workflow_state.loop_candidates),
                "parallelization_decisions": len(self.workflow_state.parallelization_decisions),
                "has_transformed_code": bool(self.workflow_state.transformed_code),
                "validation_passed": self.workflow_state.validation_results.get("passed", False),
                "speedup": self.workflow_state.profiling_results.get("speedup", 1.0)
            }
        return {}
