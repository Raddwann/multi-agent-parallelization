"""
Dependency Analysis Agent - Analyzes data dependencies for parallelization
"""

from typing import Dict, List, Any, Set
from dataclasses import dataclass


@dataclass
class DependencyInfo:
    loop_id: str
    read_variables: Set[str]
    write_variables: Set[str]
    shared_variables: Set[str]
    private_variables: Set[str]
    reduction_variables: Dict[str, str]  # variable: operation (sum, product, etc.)
    has_dependencies: bool
    dependency_type: str  # none, loop-carried, cross-iteration
    parallelizable: bool
    recommended_clauses: List[str]


class DependencyAnalysisAgent:
    """
    Analyzes each loop and function for:
    - Data dependencies (RAW, WAR, WAW)
    - Shared vs private variables
    - Reduction opportunities
    - Parallelizability assessment
    """
    
    def __init__(self, groq_client, model: str = "llama-3.3-70b-versatile"):
        self.groq_client = groq_client
        self.model = model
    
    def analyze_dependencies(self, code: str, loop_info: Dict[str, Any]) -> DependencyInfo:
        """
        Analyze dependencies for a specific loop using LLM expertise.
        """
        system_prompt = """You are an expert in parallel programming and dependency analysis.
        Analyze C code loops for data dependencies to determine parallelization feasibility.
        
        Identify:
        1. Read-only variables (can be shared)
        2. Write variables (potential conflicts)
        3. Loop-carried dependencies (iteration dependencies)
        4. Reduction opportunities (sum, product, min, max)
        5. Private vs shared variable scoping
        6. Race conditions and data hazards
        
        Return JSON with detailed dependency analysis."""
        
        user_prompt = f"""Analyze this C code loop for parallelization:

Loop Information:
{loop_info}

Code Context:
```c
{code}
```

Determine:
- Which variables can be private vs shared
- If there are loop-carried dependencies
- Reduction opportunities
- Recommended OpenMP clauses (private, shared, reduction, etc.)
- Whether the loop is parallelizable and why

Return detailed JSON analysis."""
        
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
            # Fallback analysis
            return self._fallback_analysis(loop_info)
    
    def _fallback_analysis(self, loop_info: Dict[str, Any]) -> Dict[str, Any]:
        """Conservative fallback dependency analysis"""
        return {
            "loop_id": loop_info.get("loop_id", "unknown"),
            "read_variables": [],
            "write_variables": [],
            "shared_variables": [],
            "private_variables": [loop_info.get("variable", "i")],
            "reduction_variables": {},
            "has_dependencies": True,
            "dependency_type": "unknown",
            "parallelizable": False,
            "recommended_clauses": ["private"],
            "analysis_note": "Conservative fallback analysis - manual review recommended"
        }
    
    def analyze_all_loops(self, code: str, loops: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze dependencies for all identified loops"""
        all_analyses = []
        
        for loop in loops:
            analysis = self.analyze_dependencies(code, loop)
            all_analyses.append(analysis)
        
        return {
            "total_loops": len(loops),
            "parallelizable_loops": sum(1 for a in all_analyses if a.get("parallelizable", False)),
            "loop_analyses": all_analyses,
            "summary": self._generate_summary(all_analyses)
        }
    
    def _generate_summary(self, analyses: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate a summary of dependency analysis"""
        total = len(analyses)
        parallelizable = sum(1 for a in analyses if a.get("parallelizable", False))
        
        has_reductions = sum(1 for a in analyses if a.get("reduction_variables"))
        has_dependencies = sum(1 for a in analyses if a.get("has_dependencies", True))
        
        return {
            "total_loops": total,
            "parallelizable_count": parallelizable,
            "parallelizable_percentage": (parallelizable / total * 100) if total > 0 else 0,
            "loops_with_reductions": has_reductions,
            "loops_with_dependencies": has_dependencies,
            "recommendation": "good candidate" if parallelizable > total * 0.5 else "limited parallelism"
        }
    
    def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute dependency analysis task"""
        code = input_data.get("code", "")
        loops = input_data.get("loops", [])
        
        if not code or not loops:
            return {"error": "Missing code or loop information"}
        
        return self.analyze_all_loops(code, loops)
