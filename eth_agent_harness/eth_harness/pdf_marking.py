"""Compatibility imports for the shared, format-independent marking reader."""

from .grading_preparation import (BATCH_FIELDS, FAILURE_REASON, LEGACY_POLICY,
                                  MARKING_SYSTEM, POLICY, QUESTION_FIELDS,
                                  RESPONSE_FIELDS, SOURCE_KINDS, prepare_marking,
                                  validate_marking)


def prepare_pdf_marking(run, materials, cases, inventory, client, *, progress=None):
    """Retain the former entry point while using the shared preparation path."""
    return prepare_marking(run, materials, cases, inventory, client, progress=progress)
