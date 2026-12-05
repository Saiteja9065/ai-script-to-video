import io
import zipfile
import requests


def build_videos_zip(downloads: dict[str, dict]) -> bytes:
    """Package generated language MP4 payloads from one job into an in-memory ZIP."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for language, item in downloads.items():
            filename = item.get("filename") or f"{language}.mp4"
            zf.writestr(filename, item["data"])
    return buffer.getvalue()


def fetch_job_downloads(api_url: str, job: dict) -> dict[str, dict]:
    """Fetch completed MP4 bytes once per job so reruns never re-download or regenerate."""
    outputs = job.get("outputs", {})
    details = job.get("output_details", {})
    downloads: dict[str, dict] = {}
    for language, path in outputs.items():
        output = details.get(language, {})
        filename = output.get("filename") or path.replace("\\", "/").split("/")[-1]
        download_url = (
            f"{api_url}{output['download_url']}"
            if output.get("download_url")
            else f"{api_url}/download/{filename}"
        )
        file_response = requests.get(download_url, timeout=30)
        file_response.raise_for_status()
        downloads[language] = {
            "path": path,
            "filename": filename,
            "download_url": download_url,
            "duration_seconds": output.get("duration_seconds"),
            "data": file_response.content,
            "mime": "video/mp4",
        }
    return downloads
