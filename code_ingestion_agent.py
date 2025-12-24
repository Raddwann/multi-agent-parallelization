"""
Code Ingestion Agent - Parses C code and produces abstract representation
"""

import re
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass


@dataclass
class LoopInfo:
    loop_id: str
    loop_type: str  # for, while, do-while
    start_line: int
    end_line: int
    loop_variable: str
    bounds: Dict[str, Any]
    body_lines: List[str]
    nesting_level: int
    parent_loop_id: str = None


@dataclass
class FunctionInfo:
    name: str
    start_line: int
    end_line: int
    parameters: List[str]
    return_type: str
    calls_made: List[str]


class CodeIngestionAgent:
    """
    Parses C code using regex-based analysis to identify:
    - Loop structures (for, while, do-while)
    - Function definitions and calls
    - Array accesses
    - Control flow structures
    """
    
    def __init__(self, groq_client, model: str = "llama-3.3-70b-versatile"):
        self.groq_client = groq_client
        self.model = model
        self.loops: List[LoopInfo] = []
        self.functions: List[FunctionInfo] = []
    
    def parse_code(self, code: str) -> Dict[str, Any]:
        """
        Parse C code and extract structural information.
        Uses LLM to assist with complex parsing.
        """
        lines = code.split('\n')
        
        # Use LLM for sophisticated code analysis
        system_prompt = """You are a C code parser specialized in identifying loop structures, 
        function definitions, array accesses, and control flow for parallelization analysis.
        
        Analyze the provided C code and return a JSON object with:
        1. loops: List of loops with type, bounds, variables, nesting level
        2. functions: List of functions with names, parameters, return types
        3. array_accesses: List of array access patterns
        4. control_flow: Branches, conditionals, and complexity
        
        Be precise and thorough in your analysis."""
        
        user_prompt = f"""Analyze this C code for parallelization:

```c
{code}
```

Return a detailed JSON analysis of loops, functions, arrays, and control flow."""
        
        try:
            response = self.groq_client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,
                max_tokens=4000
            )
            
            result_text = response.choices[0].message.content
            
            # Extract JSON from markdown if present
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
            
            # Enhance with basic regex parsing for verification
            self._basic_loop_detection(code)
            
            return {
                "loops": analysis.get("loops", []),
                "functions": analysis.get("functions", []),
                "array_accesses": analysis.get("array_accesses", []),
                "control_flow": analysis.get("control_flow", {}),
                "total_lines": len(lines),
                "complexity_score": self._estimate_complexity(code)
            }
            
        except Exception as e:
            # Fallback to basic regex-based parsing
            return self._fallback_parse(code)
    
    def _basic_loop_detection(self, code: str) -> List[Dict[str, Any]]:
        """Basic regex-based loop detection as fallback/verification"""
        loops = []
        
        # Simple for loop pattern
        for_pattern = r'for\s*\(\s*(\w+)\s*=\s*([^;]+);\s*([^;]+);\s*([^)]+)\)'
        for match in re.finditer(for_pattern, code):
            loops.append({
                "type": "for",
                "variable": match.group(1),
                "init": match.group(2).strip(),
                "condition": match.group(3).strip(),
                "increment": match.group(4).strip()
            })
        
        return loops
    
    def _estimate_complexity(self, code: str) -> int:
        """Estimate code complexity based on various metrics"""
        complexity = 0
        
        # Count loops
        complexity += len(re.findall(r'\bfor\b|\bwhile\b', code)) * 2
        
        # Count conditionals
        complexity += len(re.findall(r'\bif\b|\belse\b|\bswitch\b', code))
        
        # Count function calls
        complexity += len(re.findall(r'\w+\s*\([^)]*\)', code)) * 0.5
        
        # Count nested structures (approximate)
        max_nesting = code.count('{') // 2
        complexity += max_nesting * 3
        
        return int(complexity)
    
    def _fallback_parse(self, code: str) -> Dict[str, Any]:
        """Fallback parsing when LLM fails"""
        return {
            "loops": self._basic_loop_detection(code),
            "functions": [],
            "array_accesses": [],
            "control_flow": {"complexity": "unknown"},
            "total_lines": len(code.split('\n')),
            "complexity_score": self._estimate_complexity(code),
            "note": "Fallback parsing used - limited analysis"
        }
    
    def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the code ingestion task"""
        code = input_data.get("code", "")
        if not code:
            return {"error": "No code provided"}
        
        return self.parse_code(code)
