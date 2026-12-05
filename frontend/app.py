import time
import requests
import streamlit as st

try:
    from frontend.downloads import build_videos_zip, fetch_job_downloads
except ModuleNotFoundError:  # When Streamlit runs frontend/app.py directly without repo root on sys.path
    from downloads import build_videos_zip, fetch_job_downloads

st.set_page_config(page_title="AI Script-to-Video", page_icon="🎬", layout="centered")
st.title("🎬 AI Script-to-Video Generator")
st.caption("MVP: script → scene plan → English/Telugu narration → vertical MP4")
api_url = st.sidebar.text_input("Backend URL", "http://localhost:8000").rstrip("/")

st.session_state.setdefault("active_job", None)


def _clear_active_job():
    st.session_state["active_job"] = None


with st.form("generate_form"):
    title = st.text_input("Video title", "My AI Video")
    script = st.text_area("Enter your script", height=240,
                          placeholder="Paste your story or narration script here...")
    col1, col2 = st.columns(2)
    with col1:
        english = st.checkbox("Generate English", value=True)
    with col2:
        telugu = st.checkbox("Generate Telugu", value=True)
    max_scenes = st.slider("Maximum scenes", 1, 12, 6)
    target_duration = st.number_input("Target duration (seconds)", 15, 180, 60)
    with st.expander("Animation & transition options"):
        motion_choice = st.selectbox(
            "Camera motion preset",
            ["Auto (varied)", "ken_burns", "zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down"],
            index=0,
        )
        transition_choice = st.selectbox(
            "Scene transition",
            ["fade", "dissolve", "slideleft", "slideright", "wipeleft", "wiperight"],
            index=0,
        )
    submitted = st.form_submit_button("Generate videos", type="primary")

if submitted:
    if len(script.strip()) < 10:
        st.error("Enter a script containing at least 10 characters.")
    elif not (english or telugu):
        st.error("Select at least one language.")
    else:
        try:
            payload = {
                "script": script, "title": title, "generate_english": english,
                "generate_telugu": telugu, "max_scenes": max_scenes,
                "target_duration_seconds": int(target_duration), "aspect_ratio": "9:16",
                "transition": transition_choice,
            }
            if motion_choice != "Auto (varied)":
                payload["motion"] = motion_choice
            response = requests.post(f"{api_url}/generate", json=payload, timeout=30)
            response.raise_for_status()
            job_id = response.json()["job_id"]
            st.info(f"Job ID: {job_id}")
            status_area = st.empty()
            progress = st.progress(0)
            while True:
                status_response = requests.get(f"{api_url}/jobs/{job_id}", timeout=15)
                status_response.raise_for_status()
                job = status_response.json()
                status_area.write(f"**{job['status'].upper()}** - {job.get('message', '')}")
                if job["status"] == "completed":
                    progress.progress(100)
                    downloads = fetch_job_downloads(api_url, job)
                    zip_bytes = build_videos_zip(downloads) if len(downloads) > 1 else None
                    st.session_state["active_job"] = {
                        "job_id": job_id,
                        "status": job["status"],
                        "message": job.get("message", ""),
                        "outputs": dict(job.get("outputs", {})),
                        "output_details": dict(job.get("output_details", {})),
                        "warnings": list(job.get("warnings", [])),
                        "error": job.get("error"),
                        "downloads": downloads,
                        "zip_bytes": zip_bytes,
                    }
                    break
                if job["status"] == "failed":
                    st.session_state["active_job"] = {
                        "job_id": job_id,
                        "status": job["status"],
                        "message": job.get("message", ""),
                        "outputs": {},
                        "output_details": {},
                        "warnings": list(job.get("warnings", [])),
                        "error": job.get("error") or "Generation failed",
                        "downloads": {},
                        "zip_bytes": None,
                    }
                    break
                time.sleep(3)
        except requests.RequestException as exc:
            st.error(f"Could not reach the backend: {exc}")

active_job = st.session_state.get("active_job")
if active_job:
    with st.container(border=True):
        job_id = active_job["job_id"]
        st.subheader("Generated videos")
        st.caption(f"Job ID: `{job_id}`")

        error_msg = active_job.get("error") or "Generation failed"
        for warning in active_job.get("warnings", []):
            if active_job.get("status") == "failed" and warning == error_msg:
                continue
            st.warning(warning)

        if active_job.get("status") == "failed":
            st.error(error_msg)
        elif active_job.get("status") == "completed":
            downloads = active_job.get("downloads", {})
            if downloads:
                cols = st.columns(len(downloads))
                for col, (language, item) in zip(cols, downloads.items()):
                    with col:
                        duration = item.get("duration_seconds")
                        if duration is not None:
                            st.caption(f"{language.title()} duration: {duration:.2f} seconds")
                        st.download_button(
                            f"Download {language.title()} video",
                            data=item["data"],
                            file_name=item["filename"],
                            mime=item.get("mime", "video/mp4"),
                            key=f"download_{job_id}_{language}",
                            on_click="ignore",
                            width="stretch",
                            icon=":material/download:",
                        )

            zip_bytes = active_job.get("zip_bytes")
            if zip_bytes:
                st.download_button(
                    "Download both videos",
                    data=zip_bytes,
                    file_name=f"videos_{job_id[:8]}.zip",
                    mime="application/zip",
                    key=f"download_zip_{job_id}",
                    on_click="ignore",
                    width="stretch",
                    icon=":material/folder_zip:",
                )

        st.button(
            "New generation / Clear results",
            key="clear_results_button",
            on_click=_clear_active_job,
            icon=":material/refresh:",
        )
