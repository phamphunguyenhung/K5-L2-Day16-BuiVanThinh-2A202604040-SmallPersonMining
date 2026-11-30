# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A02
# @created: 2026-11-30
# @expires: never

"""Unit tests for src/cvat_refactor.py."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from src.cvat_refactor import (
    TASK_B_LABELS,
    TASK_C_LABELS,
    TASK_D_ATTRIBUTES,
    TASK_D_LABELS,
    TASK_E_LABELS,
    classify_image_annotations,
    compute_ioa_smaller_xywh,
    suppress_sahi_fragments,
    write_cvat_xml,
)


class TestIoAFragmentSuppression(unittest.TestCase):
    def test_intra_sahi_containment_suppressed(self) -> None:
        # Large higher-conf SAHI box contains 2 smaller tile fragments
        aux = [
            {"bbox": [100, 100, 80, 160], "conf": 0.85},
            {"bbox": [105, 105, 30, 50], "conf": 0.72},  # fully inside -> IoA = 1.0
            {"bbox": [120, 180, 40, 70], "conf": 0.65},  # fully inside -> IoA = 1.0
            {"bbox": [300, 300, 20, 25], "conf": 0.55},  # distinct person
            {"bbox": [350, 350, 20, 25], "conf": 0.20},  # below conf 0.30
        ]
        cleaned, intra_sup, yolo_sup = suppress_sahi_fragments(aux, yolo_detections=[])
        self.assertEqual(intra_sup, 2)
        self.assertEqual(yolo_sup, 0)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned[0]["bbox"], [100, 100, 80, 160])
        self.assertEqual(cleaned[1]["bbox"], [300, 300, 20, 25])

    def test_yolo_overlap_suppressed_by_ioa_or_iou(self) -> None:
        yolo = [
            {"bbox": [50, 50, 60, 120], "conf": 0.80},
            {"bbox": [300, 50, 40, 80], "conf": 0.85},
        ]
        aux = [
            {"bbox": [55, 55, 25, 40], "conf": 0.75},    # fragment inside yolo[0] -> IoA = 1.0
            {"bbox": [300, 50, 40, 78], "conf": 0.70},   # high IoU with yolo[1]
            {"bbox": [200, 200, 15, 22], "conf": 0.60},  # novel small person
        ]
        cleaned, intra_sup, yolo_sup = suppress_sahi_fragments(aux, yolo_detections=yolo)
        self.assertEqual(intra_sup, 0)
        self.assertEqual(yolo_sup, 2)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned[0]["bbox"], [200, 200, 15, 22])

    def test_compute_ioa_smaller_invalid_box(self) -> None:
        self.assertEqual(compute_ioa_smaller_xywh([0, 0, 0, 10], [0, 0, 10, 10]), 0.0)


class TestExclusiveClassificationAndAccounting(unittest.TestCase):
    def test_exclusive_4_classes_and_accounting_invariant(self) -> None:
        gt_anns = [
            {"id": 1, "category_id": 1, "iscrowd": 0, "bbox": [10, 10, 30, 60]},   # large, YOLO matched
            {"id": 2, "category_id": 1, "iscrowd": 0, "bbox": [100, 100, 12, 20]}, # small, SAHI recovered
            {"id": 3, "category_id": 1, "iscrowd": 0, "bbox": [150, 150, 10, 18]}, # small, unrecovered
            {"id": 4, "category_id": 1, "iscrowd": 1, "bbox": [200, 200, 80, 40]}, # crowd region
        ]
        yolo = [{"bbox": [10, 10, 30, 60], "conf": 0.90}]
        aux = [
            {"bbox": [100, 100, 12, 20], "conf": 0.65},  # recovers gt 2
            {"bbox": [210, 205, 14, 24], "conf": 0.55},  # inside crowd -> CROWD_AMBIGUOUS
            {"bbox": [400, 400, 16, 22], "conf": 0.45},  # unmatched -> UNMATCHED_FP
        ]

        res = classify_image_annotations(
            image_id=999,
            file_name="000000000999.jpg",
            width=640,
            height=480,
            gt_person_anns=gt_anns,
            yolo_detections=yolo,
            aux_detections=aux,
        )

        self.assertEqual(res.detected_person_count, 1)
        self.assertEqual(res.total_small_fn, 2)
        self.assertEqual(res.recovered_small_fn, 1)
        self.assertEqual(res.unrecovered_small_fn, 1)
        self.assertEqual(res.total_small_fn, res.recovered_small_fn + res.unrecovered_small_fn)
        self.assertEqual(res.auxiliary_fp_total, 2)
        self.assertEqual(res.auxiliary_fp_crowd_ambiguous, 1)
        self.assertEqual(res.auxiliary_fp_unmatched, 1)

        labels = [b["label"] for b in res.final_qc_boxes]
        self.assertEqual(labels.count("DETECTED_PERSON"), 1)
        self.assertEqual(labels.count("RECOVERED_SMALL_PERSON"), 1)
        self.assertEqual(labels.count("UNRECOVERED_SMALL_PERSON"), 1)
        self.assertEqual(labels.count("AUXILIARY_FALSE_POSITIVE"), 2)

        fp_statuses = {
            b["review_status"]
            for b in res.final_qc_boxes
            if b["label"] == "AUXILIARY_FALSE_POSITIVE"
        }
        self.assertEqual(fp_statuses, {"CROWD_AMBIGUOUS", "UNMATCHED_FP"})

        self.assertEqual(len(res.fn_review_boxes), 2)
        rec_statuses = {b["recovery_status"] for b in res.fn_review_boxes}
        self.assertEqual(rec_statuses, {"RECOVERED", "UNRECOVERED"})


class TestXmlGenerationAndArtifacts(unittest.TestCase):
    def test_write_cvat_xml_minimal_attributes(self) -> None:
        images = [{"id": 1, "file_name": "img1.jpg", "width": 640, "height": 480}]
        anns = {
            1: [
                {
                    "label": "MISSED_SMALL_PERSON",
                    "bbox": [10, 20, 12, 18],
                    "height_px": 18.0,
                    "source_annotation_id": "42",
                    "recovery_status": "RECOVERED",
                    "review_status": "PENDING",
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_xml = Path(tmp) / "task_d.xml"
            write_cvat_xml(
                images, anns, TASK_D_LABELS, TASK_D_ATTRIBUTES, out_xml, "TEST-TASK-D"
            )
            tree = ET.parse(out_xml)
            root = tree.getroot()
            self.assertEqual(root.findtext("version"), "1.1")
            lbls = [el.findtext("name") for el in root.findall("./meta/task/labels/label")]
            self.assertEqual(lbls, ["MISSED_SMALL_PERSON"])
            attrs = [
                el.attrib["name"] for el in root.findall("./image/box/attribute")
            ]
            self.assertEqual(
                attrs,
                ["height_px", "source_annotation_id", "recovery_status", "review_status"],
            )

    def test_generated_refactored_artifacts_exist_and_invariant_holds(self) -> None:
        out_dir = Path("artifacts/cvat_refactored")
        expected_files = [
            "task_b_yolo_baseline.xml",
            "task_c_sahi_detection.xml",
            "task_d_fn_review.xml",
            "task_e_final_qc_demo.xml",
            "task_f_demo_shortlist.xml",
            "demo_shortlist.json",
            "accounting_summary.json",
        ]
        for fname in expected_files:
            self.assertTrue((out_dir / fname).exists(), f"Missing {fname}")

        summary = json.loads((out_dir / "accounting_summary.json").read_text(encoding="utf-8"))
        gt_acc = summary["gt_accounting"]
        self.assertTrue(gt_acc["invariant_holds"])
        self.assertEqual(
            gt_acc["total_small_fn"],
            gt_acc["recovered_small_fn"] + gt_acc["unrecovered_small_fn"],
        )

        shortlist = json.loads((out_dir / "demo_shortlist.json").read_text(encoding="utf-8"))
        self.assertEqual(shortlist["count"], 10)
        task_f_root = ET.parse(out_dir / "task_f_demo_shortlist.xml").getroot()
        self.assertEqual(len(task_f_root.findall("./image")), 10)

        task_b_labels = [
            el.findtext("name")
            for el in ET.parse(out_dir / "task_b_yolo_baseline.xml")
            .getroot()
            .findall("./meta/task/labels/label")
        ]
        self.assertEqual(task_b_labels, [x["name"] for x in TASK_B_LABELS])

        task_c_labels = [
            el.findtext("name")
            for el in ET.parse(out_dir / "task_c_sahi_detection.xml")
            .getroot()
            .findall("./meta/task/labels/label")
        ]
        self.assertEqual(task_c_labels, [x["name"] for x in TASK_C_LABELS])

        task_e_labels = [
            el.findtext("name")
            for el in ET.parse(out_dir / "task_e_final_qc_demo.xml")
            .getroot()
            .findall("./meta/task/labels/label")
        ]
        self.assertEqual(task_e_labels, [x["name"] for x in TASK_E_LABELS])


if __name__ == "__main__":
    unittest.main()
