"""Optional stdio MCP gateway: aggregate read-only operations under viewer credentials."""
import os
import httpx
from mcp.server.fastmcp import FastMCP
mcp=FastMCP('AISX PersonalizeIQ')
def fetch(path):
    token=os.environ['PERSONALIZEIQ_VIEWER_TOKEN']; base=os.getenv('PERSONALIZEIQ_URL','http://127.0.0.1:8000')
    with httpx.Client(base_url=base,headers={'Authorization':'Bearer '+token},timeout=30) as client:
        response=client.get(path); response.raise_for_status(); return response.json()
@mcp.tool()
def model_dashboard()->dict:
    """Return aggregate offline metrics, online signals and experiment summaries."""
    return fetch('/api/dashboard')
@mcp.tool()
def model_registry()->dict:
    """Inspect approved and candidate model versions; no deployment changes."""
    return fetch('/api/models')
@mcp.tool()
def feature_inventory()->dict:
    """Return aggregate feature metadata and suppressed segments; never raw user data."""
    return fetch('/api/features')
if __name__=='__main__':mcp.run(transport='stdio')
