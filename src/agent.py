import asyncio
import json
import os
import time
import requests
from playwright.async_api import async_playwright
import re
import zipfile
import xml.etree.ElementTree as ET
from dotenv import load_dotenv
from typing import Any, Dict

# Load environment variables from .env file
load_dotenv()

# We will use the NVIDIA NIM API key
nvidia_key = os.environ.get("NVIDIA_API_KEY") 
if not nvidia_key:
    # Use the one provided in chat if not in env
    nvidia_key = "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"

def format_llm_vision(ax_tree):
    nodes = ax_tree.get("nodes", [])
    node_map = {n["nodeId"]: n for n in nodes}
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
            
            # Extract valuable states (like checked) from properties
            properties = node.get("properties", [])
            states = []
            for prop in properties:
                p_name = prop.get("name")
                p_val = prop.get("value", {}).get("value")
                if p_name in ["checked", "selected", "required", "disabled"] and p_val == True:
                    states.append(p_name)
                elif p_name == "value" and not value:
                    value = str(p_val)

            structural_roles = ["LayoutTable", "LayoutTableRow", "LayoutTableCell", "generic", "GenericContainer", "none", "StaticText", "InlineTextBox"]
            if role in structural_roles and not name and not desc and not value and not states:
                for child_id in node.get("childIds", []):
                    traverse(child_id, depth)
                return

            line = f"{'  ' * depth}[{node_id}] {role}"
            if name: line += f" name='{name}'"
            if desc: line += f" desc='{desc}'"
            if value: line += f" value='{value}'"
            if states: line += f" state='{','.join(states)}'"
            
            lines.append(line)
            new_depth += 1

        for child_id in node.get("childIds", []):
            traverse(child_id, new_depth)

    for root in roots:
        traverse(root["nodeId"], 0)

    return "\n".join(lines)

def get_action_from_llm(vision_text, goal, current_url, past_actions, resume_text=None):
    print("Asking LLM for next action...")
    if len(vision_text) > 50000:
        vision_text = vision_text[:50000] + "\n...[TRUNCATED]..."

    history_text = "\n".join([f"Step {i+1}: {act}" for i, act in enumerate(past_actions)]) if past_actions else "None yet."
    
    resume_section = f"\n=== USER RESUME / PROFILE DETAILS ===\n{resume_text}\nUse this information when filling out forms.\n=====================================\n" if resume_text else ""

    prompt = f"""You are an autonomous browser agent controlling a virtual mouse and keyboard. Your goal: "{goal}"
{resume_section}
Current URL: {current_url}

Past Actions (last 20):
{chr(10).join(past_actions[-20:]) if past_actions else "None yet."}

🚨 CRITICAL ANTI-LOOP INSTRUCTIONS:
1. DO NOT click the same node_id twice in a row. If you just clicked node 123, do NOT click node 123 again in the next step.
2. If you're on a job search results page and clicking on jobs to open details, ONLY click new job nodes that you haven't clicked before.
3. For job applications: Navigate→Search→Click Job Listing→View Details→Click Easy Apply→Fill Form→Submit. Do NOT go back and forth.
4. If you see an "Easy Apply" or "Quick Apply" button in the current viewport, click it IMMEDIATELY. Do not scroll or click elsewhere.
5. When filling forms: Use the resume profile data. Check all required fields (marked with state='required'). DO NOT submit until all required fields are checked/filled.
6. If a page repeats (same URL visited multiple times in past actions), jump to next action or use 'done'.

Job Application Sequence:
- STEP 1: Search results page → locate job with "Easy Apply" → click job title to open details
- STEP 2: Job details page → locate "Easy Apply"/"Quick Apply" button → click it
- STEP 3: Application form → fill required fields from resume → scroll down to see all fields
- STEP 4: Submit button → verify all required fields complete → click submit
- STEP 5: Success message → go to 'done' action

Current Accessibility Tree:
{vision_text}

Respond with JSON (no markdown, no backticks):
{{
  "thought": "<Analyze current state. Are we stuck? Have we done this step before? What's the next progressive step?>",
  "action": "click" | "type" | "navigate" | "scroll_down" | "scroll_up" | "done",
  "node_id": "<element ID or empty string>",
  "text": "<text to type or URL>",
  "press_enter": <boolean>,
  "message": "<message if done>"
}}
"""

    invoke_url = "https://integrate.api.nvidia.com/v1/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {nvidia_key}",
        "Accept": "application/json"
    }
    
    payload = {
        "model": "mistralai/mistral-small-4-119b-2603",
        "reasoning_effort": "high",
        "messages": [{"role":"user", "content": prompt}],
        "max_tokens": 16384,
        "temperature": 0.10,
        "top_p": 1.00,
        "stream": False
    }

    try:
        response = requests.post(invoke_url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        response_text = data["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"Failed to fetch from Nvidia API: {e}")
        return None
        
    print(f"LLM Response: {response_text}")

    try:
        match = re.search(r"\{.*\}", response_text.replace("\n", ""), re.MULTILINE)
        if match:
             return json.loads(match.group(0))
        return json.loads(response_text)
    except Exception as e:
        print(f"Failed to parse LLM response: {response_text}")
        return None


def read_resume_text() -> str:
    """Load resume text from common file names in the workspace."""
    candidate_files = [
        "resume.txt",
        "resume.md",
        "resume.json",
        "resume.pdf",
        "resume.docx",
    ]

    for file_name in candidate_files:
        path = os.path.join(os.getcwd(), file_name)
        if not os.path.exists(path):
            continue

        try:
            if file_name.endswith(".pdf"):
                return read_pdf_text(path)
            if file_name.endswith(".docx"):
                return read_docx_text(path)

            with open(path, "r", encoding="utf-8") as f:
                return f.read().strip()
        except Exception as e:
            print(f"Warning: Failed to read {file_name}: {e}")

    return ""


def read_pdf_text(path: str) -> str:
    """Extract text from PDF resume using pypdf when available."""
    try:
        from pypdf import PdfReader
    except Exception as e:
        raise RuntimeError(
            "PDF support requires the 'pypdf' package. Install with: pip install pypdf"
        ) from e

    reader = PdfReader(path)
    chunks = []
    for page in reader.pages:
        chunks.append((page.extract_text() or "").strip())
    return "\n".join([c for c in chunks if c]).strip()


def read_docx_text(path: str) -> str:
    """Extract text from DOCX resume without external dependencies."""
    with zipfile.ZipFile(path, "r") as archive:
        xml_bytes = archive.read("word/document.xml")

    root = ET.fromstring(xml_bytes)
    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    text_nodes = root.findall(".//w:t", namespace)
    return "\n".join([node.text for node in text_nodes if node.text]).strip()


def parse_resume_with_llm(resume_text: str) -> Dict[str, Any]:
    """Parse resume into a structured profile so form filling is more reliable."""
    if not resume_text:
        return {}

    prompt = f"""Extract a structured candidate profile from the resume below.
Return only valid JSON (no markdown) with this schema:
{{
  "full_name": "",
  "email": "",
  "phone": "",
  "location": "",
  "linkedin": "",
  "github": "",
  "portfolio": "",
  "current_title": "",
  "years_experience": "",
  "skills": [],
  "education": [{{"degree":"", "institution":"", "year":""}}],
  "work_experience": [{{"company":"", "title":"", "duration":""}}],
  "certifications": [],
  "work_authorization": "",
  "notice_period": ""
}}
If a field is missing, use an empty string or empty array.

Resume text:
{resume_text[:30000]}
"""

    invoke_url = "https://integrate.api.nvidia.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {nvidia_key}",
        "Accept": "application/json"
    }
    payload = {
        "model": "mistralai/mistral-small-4-119b-2603",
        "reasoning_effort": "medium",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 4096,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": False,
    }

    try:
        response = requests.post(invoke_url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        response_text = data["choices"][0]["message"]["content"]

        match = re.search(r"\{.*\}", response_text.replace("\n", ""), re.MULTILINE)
        parsed_json = json.loads(match.group(0) if match else response_text)
        return parsed_json if isinstance(parsed_json, dict) else {}
    except Exception as e:
        print(f"Warning: Resume parsing failed: {e}")
        return {}


def build_job_apply_goal() -> str:
    """Collect minimal details and generate a strong job-apply objective."""
    platform = input("Target platform/site (default: linkedin.com/jobs): ").strip() or "linkedin.com/jobs"
    title = input("Job title / role to search: ").strip()
    location = input("Preferred location (or Remote): ").strip() or "Remote"
    limit = input("How many jobs to apply to in this run? (default: 3): ").strip() or "3"

    return (
        f"Go to {platform} and search for '{title}' jobs in '{location}' location. "
        f"On the search results page, find the first {limit} job listings that are relevant (match '{title}' and '{location}'). "
        "For each job: click it to view details, look for 'Easy Apply' or 'Quick Apply' button, click it, "
        "and fill out all required fields using the user's resume information. Do NOT navigate away from job details pages. "
        "Submit each application only when all required fields are verified as completed. "
        "Stop when you have applied to up to {limit} jobs or when no more 'Easy Apply' jobs are found."
    )


async def execute_physical_action(action_data, ax_tree, cdp_session, page):
    if not action_data:
        return False
        
    action_type = action_data.get("action")
    print(f"\n=> EXECUTING ACTION: {action_type.upper()}")
    
    if action_type == "done":
        print(f"Goal Achieved! Agent says: {action_data.get('message', 'Complete.')}")
        return True
        
    if action_type == "navigate":
        url = action_data.get("text", "")
        print(f"--> NAVIGATING TO: {url}")
        if not url.startswith("http"):
            url = "https://" + url
        await page.goto(url)
        return False
        
    if action_type == "scroll_down":
        print("--> VIRTUALLY SCROLLING DOWN")
        await page.mouse.wheel(0, 1000)
        return False
        
    if action_type == "scroll_up":
        print("--> VIRTUALLY SCROLLING UP")
        await page.mouse.wheel(0, -1000)
        return False

    target_node_id = str(action_data.get("node_id", ""))
    if not target_node_id:
        print("Error: Missing node_id for action.")
        return False

    # Find the node in the Ax Tree
    target_node = next((n for n in ax_tree["nodes"] if str(n.get("nodeId")) == target_node_id), None)
    if not target_node:
        print(f"Node {target_node_id} not found in AX tree.")
        return False
        
    backend_id = target_node.get("backendDOMNodeId")
    if not backend_id:
        print(f"Node {target_node_id} has no rendering backend ID (might be invisible).")
        return False

    # Get dimensions via CDP and use Playwright's virtual mouse
    try:
        # First, ensure the element is scrolled into view!
        try:
            await cdp_session.send("DOM.scrollIntoViewIfNeeded", {"backendNodeId": backend_id})
            await asyncio.sleep(0.5) # Allow UI to settle
        except Exception as e:
            print(f"  --> Warning: Could not scroll to node: {e}")

        try:
            box_model = await cdp_session.send("DOM.getBoxModel", {"backendNodeId": backend_id})
            quad = box_model["model"]["content"]
        except Exception as e:
            print(f"  ⚠️ CDP Protocol Error getting box model: {e}")
            print(f"  --> Attempting keyboard-based interaction as fallback...")
            
            # Fallback: Try keyboard navigation
            if action_type == "click":
                try:
                    # Try to focus via Tab and activate via Enter
                    await page.keyboard.press("Tab")
                    await page.keyboard.press("Enter")
                    await asyncio.sleep(1)
                    print(f"--> Used keyboard fallback (Tab+Enter)")
                    return False
                except Exception as kb_err:
                    print(f"  ✗ Keyboard fallback also failed: {kb_err}")
                    return False
            return False
        
        # Quad is [x1, y1, x2, y2, x3, y3, x4, y4] (top-left, top-right, bottom-right, bottom-left) relative to viewport
        center_x = (quad[0] + quad[4]) / 2
        center_y = (quad[1] + quad[5]) / 2
        
        print(f"Resolved Virtual Coords: X:{center_x} Y:{center_y}")
        
        # Move Playwright's virtual mouse to the element
        await page.mouse.move(center_x, center_y)
        
        if action_type == "click":
            print(f"--> VIRTUALLY CLICKING ELEMENT")
            await page.mouse.click(center_x, center_y)
            await asyncio.sleep(0.5)
            
        elif action_type == "type":
            print(f"--> VIRTUALLY FOCUSING & TYPING")
            await page.mouse.click(center_x, center_y)
            text_to_type = action_data.get("text", "")
            time.sleep(0.5)
            await page.keyboard.type(text_to_type, delay=50) # Type with a slight biological delay
            
            if action_data.get("press_enter"):
                print("--> EXPRESSING ENTER KEY")
                await page.keyboard.press("Enter")
                
    except Exception as e:
        print(f"Failed to execute virtual action on node {target_node_id}: {e}")
        return False

    return False

async def main():
    print("\n" + "="*50)
    print("🤖 AUTONOMOUS BROWSER AGENT INITIALIZED")
    print("="*50)
    
    # Load and parse resume if available
    resume_text = read_resume_text()
    resume_profile = parse_resume_with_llm(resume_text) if resume_text else {}

    if resume_profile:
        print("\nResume parsed successfully. Structured profile ready for form filling.")
        try:
            with open("resume_profile.json", "w", encoding="utf-8") as f:
                json.dump(resume_profile, f, indent=2)
            print("Saved parsed profile to resume_profile.json")
        except Exception as e:
            print(f"Warning: Could not save resume_profile.json: {e}")
    else:
        print(
            "\nNo parseable resume file found. Add resume.txt, resume.md, resume.json, resume.pdf, or resume.docx for better job autofill."
        )

    print("\nChoose run mode:")
    print("1) Custom task")
    print("2) Job apply mode (guided)")
    mode = input("Select mode [1/2] (default: 2): ").strip() or "2"

    if mode == "1":
        goal = input("\nEnter your goal (e.g., 'Go to google.com and search for weather in Tokyo'): ").strip()
    else:
        goal = build_job_apply_goal()
        print(f"\nGenerated job application goal:\n{goal}\n")
    
    user_data_dir = os.path.join(os.getcwd(), "chrome_profile")
    
    import subprocess
    import socket

    def is_port_in_use(port):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            return s.connect_ex(('localhost', port)) == 0

    # Start Chrome entirely detached from Python process
    if not is_port_in_use(9222):
        print("\nStarting detached Chrome process...")
        subprocess.Popen(
            f'start chrome --remote-debugging-port=9222 --user-data-dir="{user_data_dir}" --start-maximized', 
            shell=True
        )
        await asyncio.sleep(4) # Wait for browser hardware to boot up
    
    async with async_playwright() as p:
        print("\nConnecting to live browser...")
        try:
            # We connect to the external process rather than launching an owned one
            browser = await p.chromium.connect_over_cdp("http://localhost:9222")
            context = browser.contexts[0]
            page = context.pages[0] if context.pages else await context.new_page()
            
            await page.bring_to_front()
            
            # If the browser just launched fresh, it might be on about:blank
            if page.url == "about:blank":
                await page.goto("https://www.google.com")
            
            cdp_session = await context.new_cdp_session(page)
            await cdp_session.send("DOM.enable")
            await cdp_session.send("Accessibility.enable")
    
            step = 1
            past_actions = []
            max_steps = 100  # Prevent infinite loops
            applications_submitted = 0  # Track successful applications
            attempted_nodes = set()  # Track which job nodes we've already tried
            
            while step <= max_steps:
                print(f"\n--- STEP {step} / MAX {max_steps} ---")
                print(f"Applications submitted so far: {applications_submitted}")
                print("Waiting for page load and visual render...")
                try:
                    await page.wait_for_load_state("networkidle", timeout=5000)
                except:
                    pass # timeout is fine
                await asyncio.sleep(2) 
    
                print(f"Current URL: {page.url}")
                print("Extracting virtual DOM vision...")
                ax_tree = await cdp_session.send("Accessibility.getFullAXTree")
                vision_text = format_llm_vision(ax_tree)
    
                resume_context = resume_text
                if resume_profile:
                    resume_context += "\n\nStructured Profile JSON:\n" + json.dumps(resume_profile)

                # Add state context to help LLM make better decisions
                attempted_str = f"\nAlready attempted job nodes: {attempted_nodes}\nApplications submitted: {applications_submitted}"
                action = get_action_from_llm(vision_text, goal, page.url, past_actions + [attempted_str], resume_context)

                if action:
                    action_type = action.get("action")
                    node_id = action.get("node_id")
                    
                    # Track if we're clicking a job node
                    if action_type == "click" and node_id:
                        if node_id in attempted_nodes:
                            print(f"⚠️ WARNING: Already attempted node {node_id}. Breaking loop to prevent getting stuck.")
                            break
                        attempted_nodes.add(node_id)
                    
                    is_done = await execute_physical_action(action, ax_tree, cdp_session, page)

                    # Store action purely as text history
                    history_str = f"Action: {action_type}"
                    if action.get("text"): history_str += f", Text: {action.get('text')}"
                    if node_id: history_str += f", Node: {node_id}"
                    past_actions.append(history_str)
                    
                    # Check if we've submitted an application (by looking for success messages in page)
                    try:
                        page_content = await page.content()
                        if any(msg in page_content for msg in ["Your response has been recorded", "Application submitted", "application received"]):
                            applications_submitted += 1
                            print(f"✓ Application submitted! Total: {applications_submitted}")
                    except Exception as content_check_err:
                        print(f"  (Could not check page content: {type(content_check_err).__name__})")
                    
                    if is_done:
                        break
                else:
                    print("Failed to get a clear action from LLM. Retrying in 3 seconds...")
                    await asyncio.sleep(3)
                    
                step += 1
    
            # Loop completed - print summary
            if step > max_steps:
                print(f"\n⚠️ REACHED MAX STEPS ({max_steps}). Task may be incomplete.")
            else:
                print(f"\n✓ Task completed naturally at step {step}.")
            
            print(f"\n=== FINAL SUMMARY ===")
            print(f"Total applications submitted: {applications_submitted}")
            print(f"Job nodes attempted: {len(attempted_nodes)}")
            print(f"Total steps executed: {step - 1}")
            print("Task completed. Disconnecting script (Browser will remain open!)")
            
        except Exception as e:
            print(f"Error communicating with browser: {e}")
            print("To fix, close all Chrome instances manually and run the script again.")
        finally:
            # We DON'T call browser.close() or context.close(). 
            # Exiting the block just drops our connection to the websocket, leaving Chrome perfectly alive.
            pass

if __name__ == "__main__":
    asyncio.run(main())