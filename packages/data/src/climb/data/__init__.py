"""
Stage 1 of the Climb project: the hold-detection dataset pipeline.

Ingests raw route photos, pre-labels holds with a VLM or a pretrained
detector, serves a local review UI where a human corrects the boxes, and
exports a YOLO/COCO dataset. docs/data_schema.md is the schema of record.
"""
