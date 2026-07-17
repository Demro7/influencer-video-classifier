"""
pCloud API Client Module
========================
Reusable digest-authentication client for pCloud API.
Replaces the broken PyCloud username/password login.

Usage:
    from pcloud_client import login_to_pcloud, listfolder, getfolderpublink

    session, token = login_to_pcloud("your@email.com", "your_password", endpoint="api")
    result = listfolder(session, token, path="/pCloud Drive")
"""

import requests
import hashlib
from typing import Optional, Tuple, Dict, Any

DEFAULT_ENDPOINT = "https://api.pcloud.com"  # US server
# Use "https://eapi.pcloud.com" for EU server


def login_to_pcloud(
    username: str,
    password: str,
    endpoint: str = DEFAULT_ENDPOINT
) -> Tuple[requests.Session, Optional[str]]:
    """
    Authenticate with pCloud using digest authentication.

    Args:
        username: pCloud account email
        password: pCloud account password
        endpoint: API base URL (default: US server)

    Returns:
        (session, auth_token) where session is a requests.Session with 
        authenticated cookies, and auth_token may be None if pCloud 
        uses session cookies instead.

    Raises:
        Exception: If authentication fails
    """
    session = requests.Session()

    # Step 1: Get digest
    r = session.get(f"{endpoint}/getdigest", timeout=15)
    digest_data = r.json()

    if digest_data.get("result") != 0:
        raise Exception(f"getdigest failed: {digest_data}")

    digest = digest_data["digest"]

    # Step 2: Calculate passworddigest
    # Formula: sha1(password + sha1(lowercase(username)) + digest)
    username_hash = hashlib.sha1(username.lower().encode()).hexdigest()
    passworddigest = hashlib.sha1(
        (password + username_hash + digest).encode()
    ).hexdigest()

    # Step 3: Login with digest auth
    r2 = session.get(f"{endpoint}/userinfo", params={
        "username": username,
        "digest": digest,
        "passworddigest": passworddigest,
        "getauth": 1
    }, timeout=15)

    login_data = r2.json()

    if login_data.get("result") != 0:
        error = login_data.get('error', f"Result {login_data.get('result')}")
        raise Exception(f"pCloud login failed: {error}")

    auth_token = login_data.get("auth")
    return session, auth_token


def api_call(
    session: requests.Session,
    auth_token: Optional[str],
    method: str,
    endpoint: str = DEFAULT_ENDPOINT,
    **params
) -> Dict[str, Any]:
    """
    Make an authenticated pCloud API call.

    Args:
        session: requests.Session from login_to_pcloud()
        auth_token: Auth token from login_to_pcloud() (may be None)
        method: API method name, e.g. "listfolder", "getfolderpublink"
        endpoint: API base URL
        **params: Method-specific parameters

    Returns:
        JSON response as dict
    """
    if auth_token:
        params["auth"] = auth_token

    r = session.get(f"{endpoint}/{method}", params=params, timeout=30)
    return r.json()


# ===== Convenience wrappers for common methods =====

def listfolder(
    session: requests.Session,
    auth_token: Optional[str],
    path: Optional[str] = None,
    folderid: Optional[int] = None,
    endpoint: str = DEFAULT_ENDPOINT
) -> Dict[str, Any]:
    """List folder contents."""
    params = {}
    if folderid is not None:
        params["folderid"] = folderid
    if path is not None:
        params["path"] = path
    return api_call(session, auth_token, "listfolder", endpoint, **params)


def getfolderpublink(
    session: requests.Session,
    auth_token: Optional[str],
    folderid: int,
    endpoint: str = DEFAULT_ENDPOINT
) -> Dict[str, Any]:
    """Get public link for a folder."""
    return api_call(session, auth_token, "getfolderpublink", endpoint, folderid=folderid)


def userinfo(
    session: requests.Session,
    auth_token: Optional[str],
    endpoint: str = DEFAULT_ENDPOINT
) -> Dict[str, Any]:
    """Get current user info."""
    return api_call(session, auth_token, "userinfo", endpoint)


def getfilepublink(
    session: requests.Session,
    auth_token: Optional[str],
    fileid: int,
    endpoint: str = DEFAULT_ENDPOINT
) -> Dict[str, Any]:
    """Get public link for a file."""
    return api_call(session, auth_token, "getfilepublink", endpoint, fileid=fileid)


def deletefolder(
    session: requests.Session,
    auth_token: Optional[str],
    folderid: Optional[int] = None,
    path: Optional[str] = None,
    endpoint: str = DEFAULT_ENDPOINT
) -> Dict[str, Any]:
    """Delete a folder."""
    params = {}
    if folderid is not None:
        params["folderid"] = folderid
    if path is not None:
        params["path"] = path
    return api_call(session, auth_token, "deletefolder", endpoint, **params)


def createfolder(
    session: requests.Session,
    auth_token: Optional[str],
    name: str,
    folderid: Optional[int] = None,
    path: Optional[str] = None,
    endpoint: str = DEFAULT_ENDPOINT
) -> Dict[str, Any]:
    """Create a new folder."""
    params = {"name": name}
    if folderid is not None:
        params["folderid"] = folderid
    if path is not None:
        params["path"] = path
    return api_call(session, auth_token, "createfolder", endpoint, **params)


def uploadfile(
    session: requests.Session,
    auth_token: Optional[str],
    files: dict,
    folderid: Optional[int] = None,
    path: Optional[str] = None,
    endpoint: str = DEFAULT_ENDPOINT
) -> Dict[str, Any]:
    """
    Upload file(s) to pCloud.

    Args:
        files: dict for requests, e.g. {"file": ("name.jpg", data, "image/jpeg")}
        folderid: Target folder ID
        path: Target folder path
    """
    url = f"{endpoint}/uploadfile"
    params = {}
    if auth_token:
        params["auth"] = auth_token
    if folderid is not None:
        params["folderid"] = folderid
    if path is not None:
        params["path"] = path

    r = session.post(url, params=params, files=files, timeout=60)
    return r.json()


# ===== Example / Self-test =====
if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    load_dotenv()

    # Read from environment variables
    USERNAME = os.getenv("PCLOUD_USERNAME", "")
    PASSWORD = os.getenv("PCLOUD_PASSWORD", "")

    if not USERNAME or not PASSWORD:
        print("Please set PCLOUD_USERNAME and PCLOUD_PASSWORD env variables.")
        sys_exit = getattr(os, "_exit", None)
        if sys_exit:
            sys_exit(0)
        else:
            import sys
            sys.exit(0)

    print("Logging in to pCloud...")
    try:
        session, token = login_to_pcloud(USERNAME, PASSWORD)
        print("Login successful!")
        print(f"   Auth token: {token[:20]}..." if token else "   Auth: session cookies")

        # Test: list root folder
        print("\nListing root folder...")
        root = listfolder(session, token, folderid=0)
        if root.get("result") == 0:
            items = root.get("metadata", {}).get("contents", [])
            print(f"   Found {len(items)} items in root")
        else:
            print(f"   Error: {root}")

    except Exception as e:
        print(f"Error: {e}")
