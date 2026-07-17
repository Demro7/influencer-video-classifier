import os
import requests
from dotenv import load_dotenv

load_dotenv()

PCLOUD_ROOT = "campaigns"
PCLOUD_API  = "https://api.pcloud.com"
API_KEY = os.getenv("PCLOUD_API_KEY")

def list_folder(path: str) -> list[dict]:
    """List folder contents by path. Return [{name, path, isdir}]."""
    resp = requests.get(f"{PCLOUD_API}/listfolder", params={
        "path": path,
        "auth": API_KEY
    })
    resp.raise_for_status()
    data = resp.json()
    if data.get("result") != 0:
        return []
    
    contents = data.get("metadata", {}).get("contents", [])
    return [
        {
            "name": item["name"],
            "path": item["path"],
            "isdir": item["isfolder"]
        }
        for item in contents
    ]

def get_videos(influencer_path: str, campaign_path: str) -> dict:
    """
    Check scraped/{influencer}/ first.
    Fallback to done/{influencer}/{platform}/{coverage_type}/published/
    Return {videos: [pcloud_paths], source: 'scraped'|'published'}
    """
    influencer_name = os.path.basename(influencer_path.rstrip('/'))
    
    # 1. Check scraped/{influencer}/
    scraped_path = f"{campaign_path}/scraped/{influencer_name}"
    scraped_contents = list_folder(scraped_path)
    scraped_videos = [
        f["path"] for f in scraped_contents 
        if not f["isdir"] and any(f["name"].lower().endswith(ext) for ext in (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"))
    ]
    
    if scraped_videos:
        return {"videos": scraped_videos, "source": "scraped"}
        
    # 2. Fallback to done/{influencer}/{platform}/{coverage_type}/published/
    done_path = f"{campaign_path}/done/{influencer_name}"
    platforms = list_folder(done_path)
    published_videos = []
    
    for platform in platforms:
        if not platform["isdir"]:
            continue
        coverage_types = list_folder(platform["path"])
        for cov in coverage_types:
            if not cov["isdir"]:
                continue
            pub_path = f"{cov['path']}/published"
            pub_contents = list_folder(pub_path)
            published_videos.extend([
                f["path"] for f in pub_contents 
                if not f["isdir"] and any(f["name"].lower().endswith(ext) for ext in (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"))
            ])
            
    return {"videos": published_videos, "source": "published"}

def download_video(file_path: str, local_dir: str) -> str:
    """Download .mp4 to local_dir, return local path."""
    resp = requests.get(f"{PCLOUD_API}/getfilelink", params={
        "path": file_path,
        "auth": API_KEY
    })
    resp.raise_for_status()
    data = resp.json()
    if data.get("result") != 0:
        raise ValueError(f"Failed to get download link for {file_path}")
        
    hosts = data.get("hosts", [])
    if not hosts:
        raise ValueError("No hosts returned by pCloud")
        
    download_url = f"https://{hosts[0]}{data['path']}"
    safe_name = f"{os.urandom(4).hex()}_{os.path.basename(file_path)}"
    local_path = os.path.join(local_dir, safe_name)
    
    with requests.get(download_url, stream=True) as r:
        r.raise_for_status()
        with open(local_path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
                
    return local_path

def traverse_all() -> list[dict]:
    """
    Walk full tree from PCLOUD_ROOT.
    Return [{company, brand, campaign, influencer, videos, source}]
    """
    results = []
    # Assuming structure: /{PCLOUD_ROOT}/{company}/{brand}/{campaign}/{influencer}
    companies = list_folder(f"/{PCLOUD_ROOT}")
    
    for company in companies:
        if not company["isdir"] or company["name"] in ["done", "scraped"]:
            continue
            
        brands = list_folder(company["path"])
        for brand in brands:
            if not brand["isdir"]:
                continue
                
            campaigns = list_folder(brand["path"])
            for campaign in campaigns:
                if not campaign["isdir"]:
                    continue
                    
                scraped_influencers = list_folder(f"{campaign['path']}/scraped/")
                done_influencers    = list_folder(f"{campaign['path']}/done/")
                all_influencers = {i["name"]: i for i in scraped_influencers + done_influencers}.values()

                for influencer in all_influencers:
                    if not influencer["isdir"]:
                        continue
                        
                    video_info = get_videos(influencer["path"], campaign["path"])
                    if video_info["videos"]:
                        results.append({
                            "company": company["name"],
                            "brand": brand["name"],
                            "campaign": campaign["name"],
                            "influencer": influencer["name"],
                            "videos": video_info["videos"],
                            "source": video_info["source"]
                        })
                        
    return results
