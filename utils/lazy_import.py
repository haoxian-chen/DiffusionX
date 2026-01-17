"""Lazy import utilities for optional dependencies."""

import importlib
import warnings
from typing import Optional, Any


class LazyImport:
    """Lazy import wrapper for optional dependencies."""

    def __init__(self, module_name: str, import_name: Optional[str] = None):
        """Initialize lazy importer.

        Args:
            module_name: Name of module to import
            import_name: Specific object to import from module
        """
        self.module_name = module_name
        self.import_name = import_name
        self._module = None
        self._imported = None

    def _load(self):
        """Load the module when first accessed."""
        if self._module is None:
            try:
                self._module = importlib.import_module(self.module_name)
                if self.import_name:
                    self._imported = getattr(self._module, self.import_name)
            except ImportError as e:
                raise ImportError(
                    f"Optional dependency '{self.module_name}' not installed. "
                    f"Please install it with: pip install {self.module_name}"
                ) from e

    def __getattr__(self, name):
        """Get attribute from imported module."""
        self._load()
        if self.import_name:
            return getattr(self._imported, name)
        return getattr(self._module, name)

    def __call__(self, *args, **kwargs):
        """Call imported object."""
        self._load()
        if self.import_name:
            return self._imported(*args, **kwargs)
        return self._module(*args, **kwargs)


def check_dependency(module_name: str) -> bool:
    """Check if a dependency is available.

    Args:
        module_name: Name of module to check

    Returns:
        True if module is available, False otherwise
    """
    try:
        importlib.import_module(module_name)
        return True
    except ImportError:
        return False


def optional_import(module_name: str, import_name: Optional[str] = None) -> Any:
    """Import optional dependency with fallback.

    Args:
        module_name: Name of module to import
        import_name: Specific object to import from module

    Returns:
        Imported module/object or None if not available
    """
    try:
        module = importlib.import_module(module_name)
        if import_name:
            return getattr(module, import_name)
        return module
    except ImportError:
        warnings.warn(
            f"Optional dependency '{module_name}' not available. "
            f"Some functionality may be limited.",
            ImportWarning
        )
        return None