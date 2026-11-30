# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A03
# @created: 2026-11-30
# @expires: never

"""Set up CVAT Project 'T048 — PedMine — Small Person Mining', link Task 72,
create 5 refactored tasks, upload images, import CVAT 1.1 XMLs, verify counts,
and write artifacts/cvat_task_index.json.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any
import xml.etree.ElementTree as ET

import requests

DEFAULT_CVAT_URL = "http://localhost:8080"
DEFAULT_PROJECT_NAME = "T048 — PedMine — Small Person Mining"
DEFAULT_IMAGES_DIR = Path(r"C:\Users\ppnh1\Downloads\DeA_data_coco200_dongnguoi\images\pool")
DEFAULT_SHORTLIST_JSON = Path("artifacts/cvat_refactored/demo_shortlist.json")
DEFAULT_INDEX_OUT = Path("artifacts/cvat_task_index.json")

MASTER_TASK_ID = 72
MASTER_TASK_NAME = "T048-00-MASTER-EVIDENCE"
MASTER_EXPECTED_FRAMES = 53
MASTER_EXPECTED_SHAPES = 1998

TASK_SPECS: list[dict[str, Any]] = [
    {
        "key": "task_b",
        "name": "T048-01-YOLO-BASELINE",
        "xml_path": Path("artifacts/cvat_refactored/task_b_yolo_baseline.xml"),
        "expected_frames": 53,
        "use_shortlist": False,
    },
    {
        "key": "task_c",
        "name": "T048-02-SAHI-DETECTION",
        "xml_path": Path("artifacts/cvat_refactored/task_c_sahi_detection.xml"),
        "expected_frames": 53,
        "use_shortlist": False,
    },
    {
        "key": "task_d",
        "name": "T048-03-FALSE-NEGATIVE-REVIEW",
        "xml_path": Path("artifacts/cvat_refactored/task_d_fn_review.xml"),
        "expected_frames": 53,
        "use_shortlist": False,
    },
    {
        "key": "task_e",
        "name": "T048-04-FINAL-QC-DEMO",
        "xml_path": Path("artifacts/cvat_refactored/task_e_final_qc_demo.xml"),
        "expected_frames": 53,
        "use_shortlist": False,
    },
    {
        "key": "task_f",
        "name": "T048-05-DEMO-SHORTLIST",
        "xml_path": Path("artifacts/cvat_refactored/task_f_demo_shortlist.xml"),
        "expected_frames": 10,
        "use_shortlist": True,
    },
]

# Exact label colors required across the project (Master Task 72 + Tasks B-F)
LABEL_COLORS: dict[str, str] = {
    "GT_PERSON": "#22c55e",
    "YOLO_PERSON": "#3b82f6",
    "SAHI_PERSON": "#f59e0b",
    "MISSED_SMALL_PERSON": "#ef4444",
    "DETECTED_PERSON": "#22c55e",
    "RECOVERED_SMALL_PERSON": "#3b82f6",
    "UNRECOVERED_SMALL_PERSON": "#ef4444",
    "AUXILIARY_FALSE_POSITIVE": "#f59e0b",
}


def get_cvat_token(explicit_token: str | None = None, username: str = "hungpham") -> str:
    """Resolve CVAT API token from CLI arg, env var, or local docker container."""
    if explicit_token:
        return explicit_token.strip()
    env_tok = os.environ.get("CVAT_TOKEN", "").strip()
    if env_tok:
        return env_tok

    py_cmd = (
        "from django.contrib.auth import get_user_model; "
        "from rest_framework.authtoken.models import Token; "
        f"U = get_user_model(); u = U.objects.get(username='{username}'); "
        "t, _ = Token.objects.get_or_create(user=u); "
        "print(t.key)"
    )
    out = subprocess.check_output(
        ["docker", "exec", "cvat_server", "python3", "manage.py", "shell", "-c", py_cmd],
        text=True,
        stderr=subprocess.STDOUT,
    )
    for line in reversed(out.strip().splitlines()):
        tok = line.strip()
        if tok and " " not in tok and len(tok) >= 20:
            return tok
    raise RuntimeError(f"Could not parse CVAT token from docker output:\n{out}")


def parse_xml_spec(xml_path: Path) -> tuple[list[str], int, list[dict[str, Any]]]:
    """Return (image_names, box_count, label_defs) from a CVAT 1.1 XML file."""
    root = ET.parse(xml_path).getroot()
    image_names = [img.attrib["name"] for img in root.findall("image")]
    box_count = sum(len(img.findall("box")) for img in root.findall("image"))
    labels: list[dict[str, Any]] = []
    for lbl_el in root.findall(".//meta/task/labels/label"):
        name = lbl_el.findtext("name", "").strip()
        color = LABEL_COLORS.get(name, lbl_el.findtext("color", "#22c55e").strip())
        attrs: list[dict[str, Any]] = []
        for attr_el in lbl_el.findall("./attributes/attribute"):
            attrs.append(
                {
                    "name": attr_el.findtext("name", "").strip(),
                    "mutable": attr_el.findtext("mutable", "False").strip().lower() == "true",
                    "input_type": attr_el.findtext("input_type", "text").strip() or "text",
                    "default_value": attr_el.findtext("default_value") or "",
                    "values": [""],
                }
            )
        labels.append(
            {
                "name": name,
                "color": color,
                "type": lbl_el.findtext("type", "rectangle").strip() or "rectangle",
                "attributes": attrs,
            }
        )
    return image_names, box_count, labels


def build_union_project_labels(
    base_url: str,
    headers: dict[str, str],
    xml_paths: list[Path],
) -> list[dict[str, Any]]:
    """Merge label & attribute definitions from Task 72 and all XMLs."""
    merged: dict[str, dict[str, Any]] = {}

    def _merge_label(lbl: dict[str, Any]) -> None:
        name = lbl["name"]
        if name not in merged:
            merged[name] = {
                "name": name,
                "color": LABEL_COLORS.get(name, lbl.get("color", "#22c55e")),
                "type": lbl.get("type", "rectangle"),
                "attributes": {},
            }
        attr_map = merged[name]["attributes"]
        for attr in lbl.get("attributes", []):
            aname = attr["name"]
            if aname not in attr_map:
                attr_map[aname] = {
                    "name": aname,
                    "mutable": bool(attr.get("mutable", False)),
                    "input_type": attr.get("input_type", "text"),
                    "default_value": attr.get("default_value") or "",
                    "values": attr.get("values") or [""],
                }

    # Include Task 72 existing labels so linking Task 72 preserves all 1,998 annotations
    r = requests.get(f"{base_url}/api/labels", params={"task_id": MASTER_TASK_ID}, headers=headers, timeout=30)
    r.raise_for_status()
    for lbl in r.json().get("results", []):
        _merge_label(lbl)

    for xp in xml_paths:
        _, _, xml_labels = parse_xml_spec(xp)
        for lbl in xml_labels:
            _merge_label(lbl)

    result: list[dict[str, Any]] = []
    for name, data in merged.items():
        result.append(
            {
                "name": name,
                "color": data["color"],
                "type": data["type"],
                "attributes": list(data["attributes"].values()),
            }
        )
    return result


def get_or_create_project(
    base_url: str,
    headers: dict[str, str],
    project_name: str,
    labels_payload: list[dict[str, Any]],
) -> int:
    """Return existing project ID by name or create a new project with union labels."""
    r = requests.get(f"{base_url}/api/projects", params={"page_size": 100}, headers=headers, timeout=30)
    r.raise_for_status()
    for proj in r.json().get("results", []):
        if proj["name"] == project_name:
            return int(proj["id"])

    create_resp = requests.post(
        f"{base_url}/api/projects",
        headers=headers,
        json={"name": project_name, "labels": labels_payload},
        timeout=30,
    )
    create_resp.raise_for_status()
    return int(create_resp.json()["id"])


def wait_for_request(base_url: str, headers: dict[str, str], rq_id: str, timeout_s: int = 180) -> None:
    """Poll CVAT /api/requests/{rq_id} until finished or failed."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = requests.get(f"{base_url}/api/requests/{rq_id}", headers=headers, timeout=30)
        if r.status_code == 404:
            time.sleep(1.0)
            continue
        r.raise_for_status()
        data = r.json()
        status = data.get("status")
        if status == "finished":
            return
        if status == "failed":
            raise RuntimeError(f"CVAT background request {rq_id} failed: {data.get('message')}")
        time.sleep(1.0)
    raise TimeoutError(f"CVAT background request {rq_id} timed out after {timeout_s}s")


def wait_for_task_size(
    base_url: str,
    headers: dict[str, str],
    task_id: int,
    expected_size: int,
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Poll GET /api/tasks/{task_id} until size > 0 and equals expected_size."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = requests.get(f"{base_url}/api/tasks/{task_id}", headers=headers, timeout=30)
        r.raise_for_status()
        task_data = r.json()
        size = int(task_data.get("size") or 0)
        if size > 0 and size >= expected_size:
            return task_data
        time.sleep(1.0)
    raise TimeoutError(f"Task {task_id} did not reach size={expected_size} within {timeout_s}s")


def find_task_in_project(
    base_url: str,
    headers: dict[str, str],
    project_id: int,
    task_name: str,
) -> dict[str, Any] | None:
    """Find an existing task by name inside a project."""
    r = requests.get(
        f"{base_url}/api/tasks",
        params={"project_id": project_id, "page_size": 100},
        headers=headers,
        timeout=30,
    )
    r.raise_for_status()
    for t in r.json().get("results", []):
        if t["name"] == task_name:
            return t
    return None


def link_master_task(
    base_url: str,
    headers: dict[str, str],
    project_id: int,
) -> None:
    """Link Task 72 to project and rename to T048-00-MASTER-EVIDENCE without touching annotations."""
    r = requests.get(f"{base_url}/api/tasks/{MASTER_TASK_ID}", headers=headers, timeout=30)
    r.raise_for_status()
    cur = r.json()
    if cur.get("project_id") != project_id:
        patch_resp = requests.patch(
            f"{base_url}/api/tasks/{MASTER_TASK_ID}",
            headers=headers,
            json={"project_id": project_id},
            timeout=30,
        )
        patch_resp.raise_for_status()
    if cur.get("name") != MASTER_TASK_NAME:
        rename_resp = requests.patch(
            f"{base_url}/api/tasks/{MASTER_TASK_ID}",
            headers=headers,
            json={"name": MASTER_TASK_NAME},
            timeout=30,
        )
        rename_resp.raise_for_status()


def create_and_populate_task(
    base_url: str,
    headers: dict[str, str],
    project_id: int,
    task_name: str,
    image_names: list[str],
    images_dir: Path,
    xml_path: Path,
    expected_frames: int,
    expected_boxes: int,
) -> int:
    """Create a task in project, upload images, wait for size > 0, and import CVAT 1.1 XML."""
    existing = find_task_in_project(base_url, headers, project_id, task_name)
    if existing is not None:
        task_id = int(existing["id"])
        ann_r = requests.get(f"{base_url}/api/tasks/{task_id}/annotations", headers=headers, timeout=30)
        ann_r.raise_for_status()
        existing_shapes = len(ann_r.json().get("shapes", []))
        if int(existing.get("size") or 0) == expected_frames and existing_shapes == expected_boxes:
            print(f"[SKIP] Task {task_id} ({task_name}) already populated: {expected_frames} frames, {existing_shapes} shapes.")
            return task_id
    else:
        create_resp = requests.post(
            f"{base_url}/api/tasks",
            headers=headers,
            json={"name": task_name, "project_id": project_id},
            timeout=30,
        )
        create_resp.raise_for_status()
        task_id = int(create_resp.json()["id"])
        print(f"[CREATE] Task {task_id}: {task_name}")

        # Upload images
        files = []
        handles = []
        try:
            for idx, fname in enumerate(image_names):
                fpath = images_dir / fname
                if not fpath.exists():
                    raise FileNotFoundError(f"Missing image: {fpath}")
                fh = fpath.open("rb")
                handles.append(fh)
                files.append((f"client_files[{idx}]", (fname, fh, "image/jpeg")))

            data_resp = requests.post(
                f"{base_url}/api/tasks/{task_id}/data",
                headers=headers,
                data={"image_quality": 95, "sorting_method": "predefined"},
                files=files,
                timeout=180,
            )
            data_resp.raise_for_status()
            if data_resp.status_code == 202 and "rq_id" in data_resp.json():
                wait_for_request(base_url, headers, data_resp.json()["rq_id"])
        finally:
            for fh in handles:
                fh.close()

    wait_for_task_size(base_url, headers, task_id, expected_frames)

    # Import CVAT 1.1 XML (location=local)
    with xml_path.open("rb") as xf:
        ann_resp = requests.post(
            f"{base_url}/api/tasks/{task_id}/annotations",
            headers=headers,
            params={"format": "CVAT 1.1", "action": "create", "location": "local"},
            files={"annotation_file": (xml_path.name, xf, "application/xml")},
            timeout=120,
        )
    ann_resp.raise_for_status()
    if ann_resp.status_code == 202 and "rq_id" in ann_resp.json():
        wait_for_request(base_url, headers, ann_resp.json()["rq_id"])

    return task_id


def verify_task(
    base_url: str,
    headers: dict[str, str],
    task_id: int,
    expected_frames: int,
    expected_shapes: int,
    xml_path: str | None,
) -> dict[str, Any]:
    """Read back task metadata, jobs, and annotations to verify counts."""
    t_resp = requests.get(f"{base_url}/api/tasks/{task_id}", headers=headers, timeout=30)
    t_resp.raise_for_status()
    t_data = t_resp.json()

    a_resp = requests.get(f"{base_url}/api/tasks/{task_id}/annotations", headers=headers, timeout=60)
    a_resp.raise_for_status()
    shapes = a_resp.json().get("shapes", [])

    j_resp = requests.get(f"{base_url}/api/jobs", params={"task_id": task_id}, headers=headers, timeout=30)
    j_resp.raise_for_status()
    jobs = j_resp.json().get("results", [])
    job_ids = [int(j["id"]) for j in jobs]

    size = int(t_data.get("size") or 0)
    shape_count = len(shapes)

    if size != expected_frames:
        raise AssertionError(f"Task {task_id} frame count mismatch: got {size}, expected {expected_frames}")
    if shape_count != expected_shapes:
        raise AssertionError(f"Task {task_id} shape count mismatch: got {shape_count}, expected {expected_shapes}")

    return {
        "task_id": task_id,
        "name": t_data["name"],
        "project_id": t_data.get("project_id"),
        "task_url": f"{base_url}/tasks/{task_id}",
        "job_ids": job_ids,
        "job_urls": [f"{base_url}/tasks/{task_id}/jobs/{jid}" for jid in job_ids],
        "frame_count": size,
        "shape_count": shape_count,
        "expected_shape_count": expected_shapes,
        "verified": True,
        "xml_path": xml_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Setup CVAT Project & Tasks for T048 Day 16 Lab A")
    parser.add_argument("--cvat-url", default=DEFAULT_CVAT_URL)
    parser.add_argument("--token", default=None)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--shortlist-json", type=Path, default=DEFAULT_SHORTLIST_JSON)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_INDEX_OUT)
    args = parser.parse_args()

    base_url = args.cvat_url.rstrip("/")
    token = get_cvat_token(args.token)
    headers = {"Authorization": f"Token {token}"}

    # Validate shortlist JSON exists (source of truth for Task F's 10 frames)
    shortlist_data = json.loads(args.shortlist_json.read_text(encoding="utf-8"))
    shortlist_names = {f["file_name"] for f in shortlist_data["frames"]}

    xml_paths = [spec["xml_path"] for spec in TASK_SPECS]
    union_labels = build_union_project_labels(base_url, headers, xml_paths)
    project_id = get_or_create_project(base_url, headers, DEFAULT_PROJECT_NAME, union_labels)
    print(f"[PROJECT] {project_id}: {DEFAULT_PROJECT_NAME} (labels={len(union_labels)})")

    # Link Task 72 without touching its 1,998 annotations
    link_master_task(base_url, headers, project_id)
    print(f"[LINKED] Task {MASTER_TASK_ID} -> {MASTER_TASK_NAME} (project_id={project_id})")

    all_records: list[dict[str, Any]] = []
    all_records.append(
        verify_task(
            base_url,
            headers,
            MASTER_TASK_ID,
            MASTER_EXPECTED_FRAMES,
            MASTER_EXPECTED_SHAPES,
            xml_path=None,
        )
    )

    for spec in TASK_SPECS:
        xml_path: Path = spec["xml_path"]
        image_names, expected_boxes, _ = parse_xml_spec(xml_path)
        if spec["use_shortlist"]:
            if set(image_names) != shortlist_names:
                raise ValueError(
                    f"Task {spec['name']} XML images do not match {args.shortlist_json}"
                )
        task_id = create_and_populate_task(
            base_url=base_url,
            headers=headers,
            project_id=project_id,
            task_name=spec["name"],
            image_names=image_names,
            images_dir=args.images_dir,
            xml_path=xml_path,
            expected_frames=spec["expected_frames"],
            expected_boxes=expected_boxes,
        )
        rec = verify_task(
            base_url,
            headers,
            task_id,
            spec["expected_frames"],
            expected_boxes,
            xml_path=str(xml_path).replace("\\", "/"),
        )
        all_records.append(rec)
        print(
            f"[VERIFIED] Task {rec['task_id']} ({rec['name']}): "
            f"frames={rec['frame_count']}, shapes={rec['shape_count']}, jobs={rec['job_ids']}"
        )

    today = date.today()
    index_payload = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "14d",
            "owner": "A03",
            "created": today.isoformat(),
            "expires": (today + timedelta(days=14)).isoformat(),
        },
        "project_id": project_id,
        "project_name": DEFAULT_PROJECT_NAME,
        "project_url": f"{base_url}/projects/{project_id}",
        "tasks": all_records,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(index_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
