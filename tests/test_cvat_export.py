# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A08
# @created: 2026-11-30
# @expires: never

"""Unit tests for src/cvat_export.py."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

from PIL import Image

from src.cvat_export import (
    BOX_ATTRIBUTES,
    CVAT_LABELS,
    build_cvat_xml,
    coco_xywh_to_cvat_xyxy,
    render_qc_visualizations,
    upload_to_cvat_api,
)


class TestCocoXywhToCvatXyxy(unittest.TestCase):
    def test_valid_box(self) -> None:
        self.assertEqual(
            coco_xywh_to_cvat_xyxy([10, 20, 30, 40], 640, 480),
            (10.0, 20.0, 40.0, 60.0),
        )

    def test_clamps_to_image_bounds(self) -> None:
        self.assertEqual(
            coco_xywh_to_cvat_xyxy([-15.5, -5.0, 100.0, 50.0], 640, 480),
            (0.0, 0.0, 84.5, 45.0),
        )
        self.assertEqual(
            coco_xywh_to_cvat_xyxy([600.0, 450.0, 100.0, 80.0], 640, 480),
            (600.0, 450.0, 640.0, 480.0),
        )

    def test_completely_outside_bounds_raises(self) -> None:
        with self.assertRaises(ValueError):
            coco_xywh_to_cvat_xyxy([700, 10, 20, 20], 640, 480)
        with self.assertRaises(ValueError):
            coco_xywh_to_cvat_xyxy([-50, 10, 30, 20], 640, 480)

    def test_invalid_box_dimensions_raise(self) -> None:
        for bad_box in ([10, 10, 0, 20], [10, 10, 20, -5], [10, 10, 20], [10, 10, float("nan"), 20]):
            with self.subTest(bad_box=bad_box):
                with self.assertRaises(ValueError):
                    coco_xywh_to_cvat_xyxy(bad_box, 640, 480)

    def test_invalid_image_dimensions_raise(self) -> None:
        with self.assertRaises(ValueError):
            coco_xywh_to_cvat_xyxy([10, 10, 20, 20], 0, 480)
        with self.assertRaises(ValueError):
            coco_xywh_to_cvat_xyxy([10, 10, 20, 20], 640, -10)


class TestBuildCvatXml(unittest.TestCase):
    def test_xml_structure_labels_and_attributes(self) -> None:
        images_info = [
            {"id": 1, "file_name": "frame_001.jpg", "width": 1280, "height": 720},
            {"id": 2, "file_name": "frame_002.jpg", "width": 1280, "height": 720},
        ]
        annotations_by_image = {
            1: [
                {
                    "label": "GT_PERSON",
                    "bbox": [100, 200, 18, 32],
                    "confidence": 1.0,
                    "height_px": 32,
                    "matched_iou": 0.0,
                    "annotation_id": "gt_1",
                    "verification_status": "verified",
                },
                {
                    "label": "MISSED_SMALL_PERSON",
                    "bbox": [1260, 700, 50, 50],
                    "confidence": 0.0,
                    "height_px": 20,
                    "matched_iou": 0.0,
                    "annotation_id": "fn_1",
                    "verification_status": "needs_qc",
                },
            ],
            2: [
                {
                    "label": "YOLO_PERSON",
                    "bbox": [50, 60, 25, 45],
                    "confidence": 0.62,
                    "height_px": 45,
                    "matched_iou": 0.71,
                    "annotation_id": "yolo_2",
                    "verification_status": "matched",
                },
                {
                    "label": "SAHI_PERSON",
                    "bbox": [52, 61, 24, 44],
                    "confidence": 0.78,
                    "height_px": 44,
                    "matched_iou": 0.75,
                    "annotation_id": "sahi_2",
                    "verification_status": "matched",
                },
            ],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            out_xml = Path(tmpdir) / "nested" / "cvat.xml"
            written = build_cvat_xml(images_info, annotations_by_image, out_xml)
            self.assertTrue(written.exists())

            tree = ET.parse(written)
            root = tree.getroot()
            self.assertEqual(root.tag, "annotations")
            self.assertEqual(root.findtext("version"), "1.1")
            self.assertEqual(root.findtext("meta/task/name"), "T048-DAY16-A-SMALL-PERSON-FN")
            self.assertEqual(root.findtext("meta/task/size"), "2")

            labels = {
                el.findtext("name"): el.findtext("color")
                for el in root.findall("meta/task/labels/label")
            }
            expected_labels = {item["name"]: item["color"] for item in CVAT_LABELS}
            self.assertEqual(labels, expected_labels)

            images = root.findall("image")
            self.assertEqual(len(images), 2)
            boxes_img1 = images[0].findall("box")
            self.assertEqual(len(boxes_img1), 2)

            fn_box = boxes_img1[1]
            self.assertEqual(fn_box.attrib["label"], "MISSED_SMALL_PERSON")
            self.assertEqual(fn_box.attrib["xtl"], "1260.00")
            self.assertEqual(fn_box.attrib["ytl"], "700.00")
            self.assertEqual(fn_box.attrib["xbr"], "1280.00")
            self.assertEqual(fn_box.attrib["ybr"], "720.00")

            attr_names = [a.attrib["name"] for a in fn_box.findall("attribute")]
            self.assertEqual(attr_names, [a["name"] for a in BOX_ATTRIBUTES])
            attr_map = {a.attrib["name"]: a.text for a in fn_box.findall("attribute")}
            self.assertEqual(attr_map["annotation_id"], "fn_1")
            self.assertEqual(attr_map["verification_status"], "needs_qc")


class TestQcAndApiHelpers(unittest.TestCase):
    def test_render_qc_visualizations_creates_png(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_path = tmp / "sample.jpg"
            Image.new("RGB", (800, 600), color=(40, 40, 40)).save(img_path)

            images_info = [{"id": 1, "file_name": "sample.jpg", "path": str(img_path), "width": 800, "height": 600}]
            anns = {
                1: [
                    {"label": "GT_PERSON", "bbox": [100, 120, 20, 30], "height_px": 30, "confidence": 1.0},
                    {"label": "MISSED_SMALL_PERSON", "bbox": [300, 250, 14, 22], "height_px": 22, "confidence": 0.0},
                ]
            }
            out_dir = tmp / "qc_out"
            rendered = render_qc_visualizations(images_info, anns, out_dir)
            self.assertEqual(len(rendered), 1)
            self.assertTrue(rendered[0].exists())
            with Image.open(rendered[0]) as out_img:
                self.assertEqual(out_img.size, (800, 600))

    def test_upload_to_cvat_api_missing_token_returns_error(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            res = upload_to_cvat_api("T048", [], "dummy.xml", token=None)
        self.assertFalse(res["ok"])
        self.assertIn("Missing CVAT API token", res["error"])


if __name__ == "__main__":
    unittest.main()
