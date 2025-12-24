"""
Code Transformation Agent - Applies OpenMP pragmas and transformations
"""

import re
from typing import Dict, List, Any


class CodeTransformationAgent:
    """
    Automatically inserts OpenMP pragmas and performs necessary refactorings:
    - Adds #pragma omp directives
    - Adjusts variable scoping
    - Extracts loops into functions if needed
    - Ensures proper OpenMP headers
    """
    
    def __init__(self, groq_client, model: str = "llama-3.3-70b-versatile"):
        self.groq_client = groq_client
        self.model = model
    
    def transform_code(
        self,
        original_code: str,
        parallelization_decisions: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Transform the original code by applying OpenMP pragmas based on decisions.
        Uses LLM to generate correct transformations.
        """
        system_prompt = """You are an expert in OpenMP parallel programming.
        Transform C code by adding OpenMP pragmas according to the parallelization decisions.
        
        Rules:
        1. Add #include <omp.h> at the top if not present
        2. Insert #pragma omp directives before the appropriate loops
        3. Include all necessary clauses (private, shared, reduction, schedule)
        4. Maintain code correctness and formatting
        5. Add comments explaining the parallelization
        6. Ensure proper variable scoping
        
        Return the transformed code with clear explanations."""
        
        decisions_text = "\n".join([
            f"Loop {i+1}: {d.get('pragma_type', 'none')} with clauses: {d.get('clauses', [])}, "
            f"scheduling: {d.get('scheduling', 'static')}"
            for i, d in enumerate(parallelization_decisions)
            if d.get('should_parallelize', False)
        ])
        
        user_prompt = f"""Transform this C code by applying OpenMP parallelization:

Original Code:
```c
{original_code}
```

Parallelization Decisions:
{decisions_text}

Generate the transformed code with:
1. OpenMP header included
2. Appropriate #pragma omp directives
3. Correct clauses and scheduling
4. Comments explaining each parallelization
5. Maintained code structure and correctness

Return the complete transformed code."""
        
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
            
            # Extract code
            transformed_code = result_text
            if "```c" in result_text:
                code_start = result_text.find("```c") + 4
                code_end = result_text.find("```", code_start)
                transformed_code = result_text[code_start:code_end].strip()
            elif "```" in result_text:
                code_start = result_text.find("```") + 3
                code_end = result_text.find("```", code_start)
                transformed_code = result_text[code_start:code_end].strip()
            
            # Verify OpenMP header
            if "#include <omp.h>" not in transformed_code and "#include<omp.h>" not in transformed_code:
                transformed_code = "#include <omp.h>\n\n" + transformed_code
            
            return {
                "transformed_code": transformed_code,
                "transformations_applied": len([d for d in parallelization_decisions if d.get('should_parallelize', False)]),
                "success": True,
                "notes": self._extract_transformation_notes(result_text)
            }
            
        except Exception as e:
            return self._fallback_transform(original_code, parallelization_decisions)
    
    def _extract_transformation_notes(self, llm_response: str) -> str:
        """Extract explanatory notes from LLM response"""
        # Remove code blocks to get just the explanation
        notes = llm_response
        notes = re.sub(r'```c.*?```', '', notes, flags=re.DOTALL)
        notes = re.sub(r'```.*?```', '', notes, flags=re.DOTALL)
        return notes.strip()
    
    def _fallback_transform(
        self,
        original_code: str,
        decisions: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Fallback transformation using simple string manipulation"""
        lines = original_code.split('\n')
        transformed_lines = []
        
        # Add OpenMP header if not present
        has_omp_header = any("#include" in line and "omp.h" in line for line in lines)
        if not has_omp_header:
            transformed_lines.append("#include <omp.h>")
            transformed_lines.append("")
        
        # Simple regex-based transformation
        in_function = False
        for i, line in enumerate(lines):
            # Check if this line starts a for loop that should be parallelized
            if re.match(r'\s*for\s*\(', line):
                # Find matching decision (simplified - would need better matching)
                for decision in decisions:
                    if decision.get('should_parallelize', False):
                        # Add pragma before the loop
                        indent = len(line) - len(line.lstrip())
                        pragma = " " * indent + f"#pragma omp {decision.get('pragma_type', 'parallel for')}"
                        
                        clauses = decision.get('clauses', [])
                        if clauses:
                            pragma += " " + " ".join(clauses)
                        
                        scheduling = decision.get('scheduling', 'static')
                        if scheduling != 'static':
                            pragma += f" schedule({scheduling})"
                        
                        transformed_lines.append(pragma)
                        break
            
            transformed_lines.append(line)
        
        return {
            "transformed_code": "\n".join(transformed_lines),
            "transformations_applied": len([d for d in decisions if d.get('should_parallelize', False)]),
            "success": True,
            "notes": "Applied basic pragma insertion (fallback method)"
        }
    
    def refactor_for_parallelization(self, code: str) -> str:
        """
        Perform necessary refactorings to enable parallelization:
        - Extract complex loop bodies into functions
        - Adjust variable scoping
        - Remove loop-carried dependencies where possible
        """
        # This would use LLM for complex refactorings
        return code
    
    def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute code transformation task"""
        original_code = input_data.get("code", "")
        decisions = input_data.get("parallelization_decisions", [])
        
        if not original_code:
            return {"error": "No code provided"}
        
        if not decisions:
            return {
                "transformed_code": original_code,
                "transformations_applied": 0,
                "success": True,
                "notes": "No parallelization decisions provided"
            }
        
        return self.transform_code(original_code, decisions)
