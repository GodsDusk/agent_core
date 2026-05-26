"""Service-registry launcher.

Replaces the hard-coded ``medical/patient`` switch in the original ``main.py``
with a registry: every agent project registers its FastAPI sub-app under a
short name, and ``create_service_app(...)`` / ``create_combined_app(...)``
mount one (or many) under URL prefixes.

Typical usage in a project's ``main.py``::

    from agent_core.http import register_service, create_service_app

    register_service("medical", lambda: build_medical_app(), default_prefix="/medical")
    register_service("patient", lambda: build_patient_app(), default_prefix="/patient")

    app = create_service_app(service="medical")

For Gunicorn / uvicorn factories::

    SERVICE=medical gunicorn "myproject.main:create_app_from_env()" ...
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

from fastapi import FastAPI

AppFactory = Callable[[], FastAPI]


@dataclass(frozen=True)
class _ServiceSpec:
    name: str
    factory: AppFactory
    default_prefix: str


_REGISTRY: dict[str, _ServiceSpec] = {}
_ALIASES: dict[str, str] = {}


def register_service(
    name: str,
    factory: AppFactory,
    *,
    default_prefix: str,
    aliases: tuple[str, ...] = (),
) -> None:
    """Register an agent sub-app under ``name`` with its default mount prefix.

    ``aliases`` lets the same service be referenced by alternate spellings,
    e.g. ``register_service("medical", ..., aliases=("medical_agent",))``.
    """
    if name in _REGISTRY:
        raise ValueError(f"Service {name!r} is already registered")
    _REGISTRY[name] = _ServiceSpec(name=name, factory=factory, default_prefix=default_prefix)
    _ALIASES[name] = name
    for alias in aliases:
        _ALIASES[alias] = name


def _resolve(service: str) -> _ServiceSpec:
    canonical = _ALIASES.get(service)
    if canonical is None:
        raise ValueError(
            f"Unknown service {service!r}; registered: {sorted(_REGISTRY)}",
        )
    return _REGISTRY[canonical]


def _prefix_env(service_name: str) -> str:
    return f"{service_name.upper()}_PREFIX"


def create_service_app(
    *,
    service: str,
    prefix: str | None = None,
    gateway_title: str | None = None,
) -> FastAPI:
    """Build a FastAPI app that mounts one registered service under a prefix."""
    spec = _resolve(service)
    mount_prefix = prefix if prefix is not None else os.getenv(
        _prefix_env(spec.name), spec.default_prefix,
    )
    title = gateway_title or f"{spec.name} gateway"
    application = FastAPI(title=title, version="0.1.0")
    application.mount(mount_prefix, spec.factory())
    return application


def create_combined_app(
    *,
    services: tuple[str, ...] | None = None,
    prefixes: dict[str, str] | None = None,
    gateway_title: str = "agent_core gateway",
) -> FastAPI:
    """Build a FastAPI app that mounts multiple services on one port.

    ``services``: tuple of registered service names (defaults to all).
    ``prefixes``: optional override of ``{service_name: mount_prefix}``.
    """
    chosen = services or tuple(_REGISTRY.keys())
    overrides = prefixes or {}
    application = FastAPI(title=gateway_title, version="0.1.0")
    for name in chosen:
        spec = _resolve(name)
        mount_prefix = overrides.get(name) or os.getenv(
            _prefix_env(spec.name), spec.default_prefix,
        )
        application.mount(mount_prefix, spec.factory())
    return application


def create_app_from_env() -> FastAPI:
    """Gunicorn entrypoint: read ``SERVICE`` env var to pick a registered service.

    Set ``SERVICE=combined`` (or list comma-separated) to expose multiple
    services from one worker.
    """
    raw_service = os.getenv("SERVICE", "").strip().lower()
    if not raw_service:
        raise ValueError("SERVICE env var is required for create_app_from_env()")
    if raw_service in {"combined", "all"}:
        return create_combined_app()
    if "," in raw_service:
        names = tuple(s.strip() for s in raw_service.split(",") if s.strip())
        return create_combined_app(services=names)
    return create_service_app(service=raw_service)
