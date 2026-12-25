"""Reproducible studies, group-separated comparisons and clock transfer."""

import sys as _sys

from .report import replication as replication_report
from .transfer import query

# Preserve the module paths used by earlier study notebooks.
_sys.modules[__name__ + ".query"] = query
_sys.modules[__name__ + ".replication_report"] = replication_report
