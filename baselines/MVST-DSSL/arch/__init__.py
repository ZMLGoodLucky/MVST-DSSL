from importlib import import_module

MVSTDSSL = import_module('.MVST-DSSL', __name__).MVSTDSSL

__all__ = ['MVSTDSSL']
