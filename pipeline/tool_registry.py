"""
Tool Registry and Task-Tool Mapping for Soft Q-MoE Fusion

This module manages the global registry of tools and their mappings to tasks.
It provides:
- Global tool ID scheme (consistent across all tasks)
- Task-to-tools mapping with tool IDs
- Tool name resolution
- Validation utilities

Usage:
    from pipeline.tool_registry import get_tool_registry, get_task_tool_ids
    
    registry = get_tool_registry()
    print(f"Total unique tools: {len(registry.tool_to_id)}")
    
    brightening_tools = get_task_tool_ids("brightening")
    print(f"Tools for brightening: {brightening_tools}")
"""

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class ToolInfo:
    """Information about a tool."""
    global_id: int
    name: str
    tasks: List[str]  # Which degradations use this tool
    
    def __repr__(self) -> str:
        return f"ToolInfo(id={self.global_id}, name={self.name}, tasks={len(self.tasks)})"


class ToolRegistry:
    """
    Global registry mapping tool names to IDs and vice versa.
    
    Provides consistent tool IDs across all tasks using a global numbering scheme.
    """
    
    def __init__(self):
        """Initialize the tool registry from the task-tools mapping."""
        self.tool_to_id: Dict[str, int] = {}
        self.id_to_tool: Dict[int, str] = {}
        self.tool_to_tasks: Dict[str, List[str]] = {}
        self.task_to_tool_ids: Dict[str, List[int]] = {}
        
        # Load the task-tools mapping
        self._build_registry()
    
    def _build_registry(self):
        """
        Build the tool registry from task-tools mapping.
        
        This defines the ACTUAL tools used in 4KAgent, as provided by the user.
        """
        
        # Task to tools mapping (as string descriptions for logging)
        # The actual tools are defined in the get_tasks_tools_mapping() function
        task_tools_map = get_tasks_tools_mapping()
        
        # Step 1: Identify all unique tools
        unique_tools = set()
        for task_name, tools_list in task_tools_map.items():
            unique_tools.update(tools_list)
        
        # Step 2: Assign global IDs to each unique tool
        unique_tools_sorted = sorted(list(unique_tools))
        for tool_id, tool_name in enumerate(unique_tools_sorted):
            self.tool_to_id[tool_name] = tool_id
            self.id_to_tool[tool_id] = tool_name
            self.tool_to_tasks[tool_name] = []
        
        # Step 3: Build task-to-tool-IDs mapping
        for task_name, tools_list in task_tools_map.items():
            tool_ids = [self.tool_to_id[tool_name] for tool_name in tools_list]
            self.task_to_tool_ids[task_name] = tool_ids
            
            # Update tool_to_tasks (which degradations use each tool)
            for tool_name in tools_list:
                if task_name not in self.tool_to_tasks[tool_name]:
                    self.tool_to_tasks[tool_name].append(task_name)
    
    def get_tool_id(self, tool_name: str) -> int:
        """Get the global ID for a tool by name."""
        if tool_name not in self.tool_to_id:
            raise ValueError(f"Unknown tool: {tool_name}. Available tools: {list(self.tool_to_id.keys())}")
        return self.tool_to_id[tool_name]
    
    def get_tool_name(self, tool_id: int) -> str:
        """Get the tool name by its global ID."""
        if tool_id not in self.id_to_tool:
            raise ValueError(f"Unknown tool ID: {tool_id}. Valid range: 0-{len(self.id_to_tool)-1}")
        return self.id_to_tool[tool_id]
    
    def get_task_tool_ids(self, task_name: str) -> List[int]:
        """Get the list of tool IDs for a specific task."""
        task_lower = task_name.lower()
        for task_key in self.task_to_tool_ids.keys():
            if task_key.lower() == task_lower:
                return self.task_to_tool_ids[task_key]
        raise ValueError(f"Unknown task: {task_name}. Available tasks: {list(self.task_to_tool_ids.keys())}")
    
    def get_task_tool_names(self, task_name: str) -> List[str]:
        """Get the list of tool names for a specific task."""
        tool_ids = self.get_task_tool_ids(task_name)
        return [self.id_to_tool[tid] for tid in tool_ids]
    
    def get_num_tools(self, task_name: Optional[str] = None) -> int:
        """
        Get the number of tools.
        
        If task_name is provided, returns tools for that task.
        If None, returns total unique tools across all tasks.
        """
        if task_name is None:
            return len(self.tool_to_id)
        else:
            return len(self.get_task_tool_ids(task_name))
    
    def get_tasks(self) -> List[str]:
        """Get all available task names."""
        return list(self.task_to_tool_ids.keys())
    
    def get_tools(self) -> List[str]:
        """Get all unique tool names."""
        return list(self.tool_to_id.keys())
    
    def get_tool_info(self, tool_name: str) -> ToolInfo:
        """Get complete information about a tool."""
        return ToolInfo(
            global_id=self.tool_to_id[tool_name],
            name=tool_name,
            tasks=self.tool_to_tasks[tool_name]
        )
    
    def summary(self) -> str:
        """Get a summary of the registry."""
        lines = [
            "=" * 80,
            "TOOL REGISTRY SUMMARY",
            "=" * 80,
            f"Total unique tools: {len(self.tool_to_id)}",
            f"Total tasks: {len(self.task_to_tool_ids)}",
            "",
            "TOOLS BY TASK:",
            "-" * 80,
        ]
        
        for task_name in sorted(self.task_to_tool_ids.keys()):
            tool_ids = self.task_to_tool_ids[task_name]
            tool_names = [self.id_to_tool[tid] for tid in tool_ids]
            lines.append(f"\n{task_name} ({len(tool_names)} tools):")
            for tool_id, tool_name in zip(tool_ids, tool_names):
                lines.append(f"  [{tool_id:2d}] {tool_name}")
        
        lines.extend([
            "",
            "=" * 80,
            "TOOLS USED IN MULTIPLE TASKS:",
            "-" * 80,
        ])
        
        for tool_name, tasks in sorted(self.tool_to_tasks.items()):
            if len(tasks) > 1:
                lines.append(f"{tool_name}: {len(tasks)} tasks - {', '.join(tasks)}")
        
        return "\n".join(lines)


def get_tasks_tools_mapping() -> Dict[str, List[str]]:
    """
    Get the mapping of tasks to tools.
    
    This is the ACTUAL tool list from 4KAgent, as provided by the user.
    
    Returns:
        Dict mapping degradation name to list of tool names (string descriptions)
    """
    return {
        "brightening": [
            "HistogramEqualization",
            "GammaCorrection",
            "ConstantShift",
            "MAXIM_brightening",
            "DiffPlugin_brightening",
        ],
        
        "defocus deblurring": [
            "DRBNet",
            "IFAN",
            "Restormer_defocus",
            "DiffPlugin_defocus",
            "LaKDNet",
        ],
        
        "dehazing": [
            "XRestormer_dehazing",
            "DehazeFormer",
            "MAXIM_dehazing",
            "DiffPlugin_dehazing",
        ],
        
        "denoising": [
            "XRestormer_denoising",
            "SwinIR_denoise15",
            "SwinIR_denoise50",
            "MPRNet_denoising",
            "MAXIM_denoising",
            "Restormer_denoising",
        ],
        
        "deraining": [
            "MPRNet_deraining",
            "MAXIM_deraining",
            "XRestormer_deraining",
            "Restormer_deraining",
            "DiffPlugin_deraining",
        ],
        
        "jpeg compression artifact removal": [
            "FBCNN_blind",
            "FBCNN_qf5",
            "FBCNN_qf90",
            "SwinIR_jpeg40",
        ],
        
        "motion deblurring": [
            "Restormer_motion",
            "MPRNet_motion",
            "MAXIM_motion",
            "XRestormer_motion",
            "NAFNet_motion",
        ],
        
        "super-resolution": [
            "DiffBIR",
            "XRestormer_sr",
            "SwinIR_gan",
            "SwinIR_psnr",
            "HATPSNR",
            "HATGAN",
            "OSEDiff",
            "SwinFIR",
            "DRCT",
        ],
    }


# Global registry instance (singleton)
_global_registry: Optional[ToolRegistry] = None


def get_tool_registry() -> ToolRegistry:
    """Get the global tool registry (singleton)."""
    global _global_registry
    if _global_registry is None:
        _global_registry = ToolRegistry()
    return _global_registry


def get_task_tool_ids(task_name: str) -> List[int]:
    """Convenience function to get tool IDs for a task."""
    return get_tool_registry().get_task_tool_ids(task_name)


def get_num_tools(task_name: Optional[str] = None) -> int:
    """Convenience function to get number of tools."""
    return get_tool_registry().get_num_tools(task_name)


def print_registry_summary():
    """Print a summary of the tool registry."""
    registry = get_tool_registry()
    print(registry.summary())


if __name__ == "__main__":
    # Test the registry
    registry = get_tool_registry()
    print_registry_summary()
    
    # Test specific queries
    print("\nTest Queries:")
    print(f"Tools for 'denoising': {registry.get_task_tool_ids('denoising')}")
    print(f"Tool name for ID 5: {registry.get_tool_name(5)}")
    print(f"Total unique tools: {registry.get_num_tools()}")
    print(f"Number of tools for 'brightening': {registry.get_num_tools('brightening')}")
