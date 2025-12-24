"""
Parallelization Strategy Agent - Decides optimal parallelization approach
"""

from typing import Dict, List, Any
from dataclasses import dataclass


@dataclass
class ParallelizationDecision:
    loop_id: str
    should_parallelize: bool
    pragma_type: str  # parallel for, parallel for collapse, parallel sections, etc.
    clauses: List[str]  # private, shared, reduction, schedule, etc.
    scheduling: str  # static, dynamic, guided, auto
    chunk_size: int
    collapse_level: int
    reasoning: str
    estimated_speedup: float
    overhead_consideration: str


class ParallelizationStrategyAgent:
    """
    For each candidate loop, decides:
    - Form of parallelism (parallel for, collapse, reduction)
    - Scheduling strategy (static, dynamic, guided)
    - Balance between parallelization depth and overhead
    """
    
    def __init__(self, groq_client, model: str = "llama-3.3-70b-versatile"):
        self.groq_client = groq_client
        self.model = model
    
    def decide_strategy(
        self, 
        loop_info: Dict[str, Any], 
        dependency_info: Dict[str, Any],
        complexity_score: int
    ) -> ParallelizationDecision:
        """
        Decide the optimal parallelization strategy for a loop using LLM reasoning.
        """
        import json  # Import at method level to ensure it's available in except blocks
        
        system_prompt = """You are an OpenMP parallelization expert with deep knowledge of:
        - Different OpenMP pragma types and their use cases
        - Scheduling strategies (static, dynamic, guided, auto)
        - Overhead vs speedup tradeoffs
        - Optimal chunk sizes and collapse levels
        - When NOT to parallelize (small loops, high overhead)
        
        Provide strategic recommendations for parallelizing C code loops."""
        
        user_prompt = f"""Design an optimal parallelization strategy for this loop:

Loop Information:
{loop_info}

Dependency Analysis:
{dependency_info}

Code Complexity Score: {complexity_score}

Decide:
1. Should this loop be parallelized? (Consider overhead vs benefit)
2. What OpenMP pragma type? (parallel for, parallel for collapse, etc.)
3. What clauses? (private, shared, reduction, firstprivate, etc.)
4. What scheduling strategy? (static, dynamic, guided, auto)
5. What chunk size? (if applicable)
6. Collapse level for nested loops?
7. Estimated speedup and reasoning

Return detailed JSON with your strategic decision and rationale."""
        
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
            
            decision = json.loads(result_text)
            
            # Ensure all required fields exist with defaults
            decision.setdefault("loop_id", loop_info.get("loop_id", "unknown"))
            decision.setdefault("should_parallelize", False)
            decision.setdefault("pragma_type", "parallel for")
            decision.setdefault("clauses", [])
            decision.setdefault("scheduling", "static")
            decision.setdefault("chunk_size", 0)
            decision.setdefault("collapse_level", 1)
            decision.setdefault("reasoning", "LLM-generated decision")
            
            # Handle estimated_speedup - could be float, dict, or string
            speedup = decision.get("estimated_speedup", 1.0)
            if isinstance(speedup, dict):
                speedup = speedup.get("value", 1.0)
            try:
                decision["estimated_speedup"] = float(speedup)
            except (TypeError, ValueError):
                decision["estimated_speedup"] = 1.0
            
            decision.setdefault("overhead_consideration", "unknown")
            
            return decision
            
        except json.JSONDecodeError as e:
            print(f"Warning: Failed to parse JSON response for strategy decision: {e}")
            print(f"Raw response: {result_text[:200]}...")
            return self._conservative_decision(loop_info, dependency_info)
        except Exception as e:
            error_msg = str(e)
            if "rate_limit" in error_msg.lower() or "429" in error_msg:
                print(f"\n⚠️  RATE LIMIT WARNING:")
                print(f"   Groq API rate limit reached. Using fallback strategy.")
                print(f"   Wait a few minutes or upgrade your Groq tier.")
            else:
                print(f"Warning: Strategy decision failed: {e}")
            return self._conservative_decision(loop_info, dependency_info)
    
    def _conservative_decision(
        self, 
        loop_info: Dict[str, Any], 
        dependency_info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Conservative fallback decision"""
        parallelizable = dependency_info.get("parallelizable", False)
        
        return {
            "loop_id": loop_info.get("loop_id", "unknown"),
            "should_parallelize": parallelizable,
            "pragma_type": "parallel for" if parallelizable else "none",
            "clauses": dependency_info.get("recommended_clauses", []),
            "scheduling": "static",
            "chunk_size": 0,
            "collapse_level": 1,
            "reasoning": "Conservative fallback - parallelize only if clearly safe",
            "estimated_speedup": 1.5 if parallelizable else 1.0,
            "overhead_consideration": "unknown"
        }
    
    def _should_avoid_parallelization(self, loop_info: Dict[str, Any]) -> bool:
        """Check if loop is too small or simple to benefit from parallelization"""
        # Estimate loop iterations
        loop_type = loop_info.get("type", "")
        condition = loop_info.get("condition", "")
        
        # Very simple heuristic: avoid very small loops
        if "< 10" in condition or "< 100" in condition:
            return True
        
        return False
    
    def create_parallelization_plan(
        self,
        loops: List[Dict[str, Any]],
        dependency_analyses: List[Dict[str, Any]],
        complexity_score: int
    ) -> Dict[str, Any]:
        """Create a comprehensive parallelization plan for all loops"""
        decisions = []
        
        for loop, dep_analysis in zip(loops, dependency_analyses):
            if not self._should_avoid_parallelization(loop):
                decision = self.decide_strategy(loop, dep_analysis, complexity_score)
                decisions.append(decision)
            else:
                decisions.append({
                    "loop_id": loop.get("loop_id", "unknown"),
                    "should_parallelize": False,
                    "reasoning": "Loop too small - overhead would exceed benefit"
                })
        
        return {
            "total_decisions": len(decisions),
            "loops_to_parallelize": sum(1 for d in decisions if d.get("should_parallelize", False)),
            "decisions": decisions,
            "summary": self._create_summary(decisions)
        }
    
    def _create_summary(self, decisions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Create summary of parallelization plan"""
        total = len(decisions)
        to_parallelize = sum(1 for d in decisions if d.get("should_parallelize", False))
        
        # Safely extract speedup values, handling various types
        speedup_values = []
        for d in decisions:
            speedup = d.get("estimated_speedup", 1.0)
            # Handle if speedup is a dict or other type
            if isinstance(speedup, dict):
                speedup = speedup.get("value", 1.0)
            try:
                speedup_values.append(float(speedup))
            except (TypeError, ValueError):
                speedup_values.append(1.0)
        
        avg_speedup = sum(speedup_values) / total if total > 0 else 1.0
        
        scheduling_counts = {}
        for d in decisions:
            if d.get("should_parallelize"):
                sched = d.get("scheduling", "static")
                scheduling_counts[sched] = scheduling_counts.get(sched, 0) + 1
        
        return {
            "total_loops": total,
            "loops_to_parallelize": to_parallelize,
            "estimated_average_speedup": round(avg_speedup, 2),
            "scheduling_distribution": scheduling_counts,
            "recommendation": "Proceed with parallelization" if to_parallelize > 0 else "Limited parallelization opportunity"
        }
    
    def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute parallelization strategy task"""
        loops = input_data.get("loops", [])
        dependency_analyses = input_data.get("dependency_analyses", [])
        complexity_score = input_data.get("complexity_score", 0)
        
        if not loops or not dependency_analyses:
            return {"error": "Missing loop or dependency information"}
        
        return self.create_parallelization_plan(loops, dependency_analyses, complexity_score)