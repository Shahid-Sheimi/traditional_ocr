"""
Pytest configuration for OCR pipeline tests.
"""

import pytest


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers", "doctr: mark test as requiring Doctr OCR engine"
    )


def pytest_collection_modifyitems(config, items):
    """Skip Doctr tests if Doctr is not available."""
    try:
        import doctr
        has_doctr = True
    except ImportError:
        has_doctr = False
    
    skip_marker = pytest.mark.skip(
        reason="Doctr not installed. Install with: pip install python-doctr"
    )
    
    for item in items:
        if "doctr" in item.keywords:
            item.add_marker(skip_marker)
