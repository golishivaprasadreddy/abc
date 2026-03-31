"""
Direct job application runner for Shiva Prasad Reddy
Focuses on SDE fresher roles with a specific, targeted goal.
"""
import asyncio
import sys

# Add parent to path so we can import agent module
sys.path.insert(0, '.')
from src.agent import main as agent_main

if __name__ == "__main__":
    # The agent will read the resume.pdf we already placed
    asyncio.run(agent_main())
