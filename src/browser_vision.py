import asyncio
import json
import os
import time
from playwright.async_api import async_playwright

def format_llm_vision(ax_tree):
    """Converts the raw CDP Accessibility Tree into an LLM-friendly textual format."""
    nodes = ax_tree.get("nodes", [])
    node_map = {n["nodeId"]: n for n in nodes}
    
    # Find the root node(s)
    roots = [n for n in nodes if "parentId" not in n or n["parentId"] not in node_map]
    
    lines = []
    
    def traverse(node_id, depth):
        node = node_map.get(node_id)
        if not node: return
            
        ignored = node.get("ignored", False)
        new_depth = depth
        
        if not ignored:
            role = node.get("role", {}).get("value", "")
            name = node.get("name", {}).get("value", "")
            desc = node.get("description", {}).get("value", "")
            value = node.get("value", {}).get("value", "")
            
            # Format:   [12] button name='Submit'
            line = f"{'  ' * depth}[{node_id}] {role}"
            if name: line += f" name='{name}'"
            if desc: line += f" desc='{desc}'"
            if value: line += f" value='{value}'"
                
            lines.append(line)
            new_depth += 1
            
        for child_id in node.get("childIds", []):
            traverse(child_id, new_depth)
            
    for root in roots:
        traverse(root["nodeId"], 0)
        
    return "\n".join(lines)

async def get_browser_vision(url="https://example.com"):
    # Path where the Chrome profile will be stored.
    # It will use an existing profile here or create a new one permanently.
    user_data_dir = os.path.join(os.getcwd(), "chrome_profile")
    os.makedirs(user_data_dir, exist_ok=True)

    async with async_playwright() as p:
        # Launch using Google Chrome (not Chromium) with a permanent profile
        print(f"Launching Chrome with profile directory: {user_data_dir}")
        context = await p.chromium.launch_persistent_context(
            user_data_dir=user_data_dir,
            channel="chrome", # Use installed Google Chrome
            headless=False,   # Set to True to run invisibly
            args=["--start-maximized"] # Ensure full vision
        )

        page = await context.new_page()
        
        print(f"Navigating to {url}...")
        await page.goto(url)
        
        # Wait for the page to be fully loaded
        await page.wait_for_load_state("networkidle")

        print("Extracting Accessibility (AX) Tree via CDP...")
        # Since playwright-python doesn't expose page.accessibility natively, we use CDP
        start_time = time.time()
        cdp_session = await context.new_cdp_session(page)
        # Enable accessibility domain if necessary
        await cdp_session.send("Accessibility.enable")
        # Get the full accessibility tree
        ax_tree = await cdp_session.send("Accessibility.getFullAXTree")
        end_time = time.time()
        
        vision_time = end_time - start_time
        print(f"--- Vision Extraction Time: {vision_time:.3f} seconds ---")

        # Save the raw JSON
        vision_file = "raw_vision_ax_tree.json"
        with open(vision_file, "w", encoding="utf-8") as f:
            json.dump(ax_tree, f, indent=2)
            
        print(f"Raw Accessibility tree saved to {vision_file}")

        # Format for LLM
        llm_vision_text = format_llm_vision(ax_tree)
        llm_vision_file = "vision_for_llm.txt"
        with open(llm_vision_file, "w", encoding="utf-8") as f:
            f.write(llm_vision_text)
            
        print(f"LLM-friendly Vision tree saved to {llm_vision_file}")

        print("Closing context...")
        await context.close()

if __name__ == "__main__":
    asyncio.run(get_browser_vision("https://news.ycombinator.com"))
