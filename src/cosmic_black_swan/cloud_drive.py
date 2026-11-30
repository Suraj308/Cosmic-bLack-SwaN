"""Private, sharded Google Drive checkpoint/restore for Kaggle runs."""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
import tempfile
import shutil
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


def _drive_service():
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build
    except ImportError as exc:
        raise RuntimeError("Install cloud tools with `pip install -e '.[cloud]'`") from exc
    token_json = os.environ.get("GOOGLE_DRIVE_OAUTH_TOKEN_JSON")
    if not token_json:
        raise RuntimeError("Set GOOGLE_DRIVE_OAUTH_TOKEN_JSON through Kaggle Secrets; never store it in this repository")
    token_info = json.loads(token_json)
    credentials = Credentials.from_authorized_user_info(
        token_info,
        scopes=["https://www.googleapis.com/auth/drive.file"],
    )
    if credentials.expired and credentials.refresh_token:
        credentials.refresh(Request())
    return build("drive", "v3", credentials=credentials, cache_discovery=False)


def _folder_id(service, folder_name: str) -> str:
    configured = os.environ.get("GOOGLE_DRIVE_FOLDER_ID")
    if configured:
        return configured
    escaped_name = folder_name.replace("'", "\\'")
    query = f"name = '{escaped_name}' and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
    response = service.files().list(q=query, fields="files(id,name)", pageSize=100).execute()
    folders = response.get("files", [])
    if folders:
        return folders[0]["id"]
    created = service.files().create(
        body={"name": folder_name, "mimeType": "application/vnd.google-apps.folder"},
        fields="id",
    ).execute()
    return created["id"]


def _files_to_checkpoint(root: Path) -> list[Path]:
    excluded = {"_cbs_drive_staging", "mast_cache", ".cache"}
    files = []
    for path in root.rglob("*"):
        if not path.is_file() or any(part in excluded for part in path.relative_to(root).parts):
            continue
        if path.name.endswith((".tmp", ".part")):
            continue
        files.append(path)
    return sorted(files)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _upload_file(service, folder_id: str, path: Path, remote_name: str, mime_type: str = "application/x-tar") -> str:
    from googleapiclient.http import MediaFileUpload

    query_name = remote_name.replace("'", "\\'")
    existing = service.files().list(
        q=f"name = '{query_name}' and '{folder_id}' in parents and trashed = false",
        fields="files(id,name)",
        pageSize=10,
    ).execute().get("files", [])
    if existing:
        return existing[0]["id"]
    media = MediaFileUpload(str(path), mimetype=mime_type, resumable=True, chunksize=8 * 1024 * 1024)
    request = service.files().create(
        body={"name": remote_name, "parents": [folder_id]},
        media_body=media,
        fields="id,name,size",
    )
    response = None
    while response is None:
        _, response = request.next_chunk()
    return response["id"]


def backup_to_google_drive(data_root: Path, shard_size_mb: int = 512, folder_name: str = "Cosmic Black Swan") -> dict:
    """Create a complete snapshot in tar shards and upload shards plus a JSON index."""
    if shard_size_mb < 64:
        raise ValueError("Use shards of at least 64 MB")
    root = data_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    files = _files_to_checkpoint(root)
    if not files:
        raise ValueError("No checkpointable data files found")
    snapshot_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    service = _drive_service()
    folder = _folder_id(service, folder_name)
    target_size = shard_size_mb * 1024 * 1024
    shard_records = []
    file_records = []
    current_paths = []
    current_size = 0

    def flush_shard():
        nonlocal current_paths, current_size
        if not current_paths:
            return
        with tempfile.NamedTemporaryFile(prefix="cbs-shard-", suffix=".tar", delete=False) as handle:
            temporary_path = Path(handle.name)
        try:
            with tarfile.open(temporary_path, mode="w") as archive:
                def normalize_metadata(info: tarfile.TarInfo) -> tarfile.TarInfo:
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    info.mtime = 0
                    info.mode = 0o644
                    return info

                for item in current_paths:
                    relative = item.relative_to(root).as_posix()
                    archive.add(item, arcname=relative, recursive=False, filter=normalize_metadata)
            digest = _file_sha256(temporary_path)
            # Content-addressed shard names allow Drive to reuse identical shards
            # across snapshots instead of uploading every unchanged byte again.
            remote_name = f"cbs-shard-{digest}.tar"
            remote_id = _upload_file(service, folder, temporary_path, remote_name)
            shard_records.append({"name": remote_name, "drive_file_id": remote_id, "sha256": digest, "bytes": temporary_path.stat().st_size})
        finally:
            temporary_path.unlink(missing_ok=True)
        current_paths = []
        current_size = 0

    for path in files:
        size = path.stat().st_size
        if current_paths and current_size + size > target_size:
            flush_shard()
        current_paths.append(path)
        current_size += size
        file_records.append({"path": path.relative_to(root).as_posix(), "bytes": size, "sha256": _file_sha256(path)})
    flush_shard()

    index = {
        "snapshot_id": snapshot_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project": "Cosmic Black Swan",
        "data_root_name": root.name,
        "file_count": len(file_records),
        "total_file_bytes": int(sum(item["bytes"] for item in file_records)),
        "shards": shard_records,
        "files": file_records,
    }
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix="cbs-index-", suffix=".json", delete=False) as handle:
        json.dump(index, handle, indent=2)
        index_path = Path(handle.name)
    try:
        index_remote_name = f"cbs-{snapshot_id}-manifest.json"
        index_remote_id = _upload_file(service, folder, index_path, index_remote_name, "application/json")
    finally:
        index_path.unlink(missing_ok=True)
    result = {
        "snapshot_id": snapshot_id,
        "folder_id": folder,
        "file_count": len(file_records),
        "total_file_bytes": index["total_file_bytes"],
        "shard_count": len(shard_records),
        "manifest_drive_file_id": index_remote_id,
        "note": "Complete point-in-time snapshot; identical content-addressed shards are reused, while changed shards and snapshot indexes use additional Drive storage.",
    }
    checkpoint_dir = root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = checkpoint_dir / f"drive_{snapshot_id}.json"
    receipt = {**result, "created_utc": index["created_utc"], "files": file_records}
    temporary_receipt = receipt_path.with_suffix(".json.tmp")
    temporary_receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    temporary_receipt.replace(receipt_path)
    result["local_receipt"] = str(receipt_path)
    return result


def restore_from_google_drive(snapshot_id: str, destination: Path, folder_name: str = "Cosmic Black Swan") -> dict:
    """Restore a selected snapshot with path-traversal protection and per-shard checksums."""
    from googleapiclient.http import MediaIoBaseDownload

    service = _drive_service()
    folder = _folder_id(service, folder_name)
    safe_id = snapshot_id.strip()
    if not safe_id or any(char not in "0123456789TtZz-" for char in safe_id):
        raise ValueError("snapshot_id must be the timestamp returned by `drive-backup`")
    manifests = service.files().list(
        q=f"name = 'cbs-{safe_id}-manifest.json' and '{folder}' in parents and trashed = false",
        fields="files(id,name)",
        pageSize=10,
    ).execute().get("files", [])
    if not manifests:
        raise FileNotFoundError(f"No Drive checkpoint manifest for {safe_id}")
    manifest_id = manifests[0]["id"]
    manifest_buffer = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024)
    downloader = MediaIoBaseDownload(manifest_buffer, service.files().get_media(fileId=manifest_id), chunksize=8 * 1024 * 1024)
    done = False
    while not done:
        _, done = downloader.next_chunk()
    manifest_buffer.seek(0)
    index = json.loads(manifest_buffer.read().decode("utf-8"))
    root = destination.expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Restore destination is not empty: {root}. Restore into a new, empty directory to avoid overwriting data.")
    root.mkdir(parents=True, exist_ok=True)
    restored = 0
    with tempfile.TemporaryDirectory(prefix="cbs-restore-") as temporary_dir:
        temp_root = Path(temporary_dir)
        for shard in index["shards"]:
            shard_path = temp_root / shard["name"]
            request = service.files().get_media(fileId=shard["drive_file_id"])
            with shard_path.open("wb") as stream:
                downloader = MediaIoBaseDownload(stream, request, chunksize=8 * 1024 * 1024)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
            if _file_sha256(shard_path) != shard["sha256"]:
                raise IOError(f"Checksum mismatch for Drive shard {shard['name']}")
            with tarfile.open(shard_path, mode="r") as archive:
                for member in archive.getmembers():
                    relative = PurePosixPath(member.name)
                    if relative.is_absolute() or ".." in relative.parts or "\\" in member.name or (relative.parts and ":" in relative.parts[0]):
                        raise ValueError(f"Unsafe path in checkpoint archive: {member.name}")
                    if not member.isfile():
                        raise ValueError(f"Only regular files are allowed in checkpoint archives: {member.name}")
                    target = (root / Path(*relative.parts)).resolve()
                    if root not in target.parents and target != root:
                        raise ValueError(f"Checkpoint path escapes destination: {member.name}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source = archive.extractfile(member)
                    if source is None:
                        raise IOError(f"Could not read checkpoint member: {member.name}")
                    with source, target.open("wb") as output:
                        shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
                restored += len(archive.getmembers())
    return {
        "snapshot_id": safe_id,
        "destination": str(root),
        "files_restored_from_shards": restored,
        "manifest_file_count": index["file_count"],
        "note": "Checksum verified for each downloaded shard. Individual file checksums are recorded in the manifest.",
    }
